"""Pipecat TTS service over the local pocket-tts-stream pipeline.

``PocketTTSService`` is a pipecat ``TTSService`` that mirrors the official
``PocketTTSService`` streaming pattern (per-frame TTFB stop, ``ErrorFrame``
on failure, ``push_start_frame`` / ``push_stop_frames`` on by default) but
synthesizes through the shared pipeline: ``build_runs`` resolves markers into
``Run`` records, models come from a shared ``ModelCache`` (no weight reload
per run — R10), and voice/style/emoji processing happens upstream (G6, G12).

Concurrency (G7): pocket-tts is not thread-safe, so runs sharing a model are
serialized by a per-language ``asyncio.Lock`` held across the whole stream;
the synchronous generator is pulled with ``asyncio.to_thread`` — the only
concurrency primitive in this module (no background threads).

Errors (R14, G8): a run without a usable model/state yields ``ErrorFrame``
(``ModelLoadError`` from the cache included); a transient generation error
with a usable state is logged and the run is skipped so the stream continues.
Importing this module does no network or model work: ``TTSModel`` is never
imported here (models arrive through the injected ``ModelCache``).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.tts_service import TTSService

from pocket_tts_stream import paths
from pocket_tts_stream.model_cache import ModelCache
from pocket_tts_stream.state import VoicePackIndex
from preprocessing import build_runs

__all__ = ["PocketTTSService"]

logger = logging.getLogger(__name__)

# Mirrors pocket_tts.default_parameters (pocket-tts 3.0.2, resolved by
# uv); mirrored rather than imported so this module never imports
# pocket-tts. Re-sync when the resolved version changes.
MAX_TOKENS: int = 50
FRAMES_AFTER_EOS: int | None = None


def _pcm16(chunk: Any) -> bytes:
    """A 1-D float32 [-1, 1] chunk (torch tensor or test fake) as int16 PCM."""
    samples = np.clip(chunk.detach().cpu().numpy(), -1.0, 1.0)
    return (samples * 32767).astype(np.int16).tobytes()


def _sync_next(it: Iterator) -> Any:
    """``next()`` with ``StopIteration`` collapsed to ``None`` (thread-safe)."""
    try:
        return next(it)
    except StopIteration:
        return None


async def _audio_iterator(model: Any, state: Any, text: str) -> AsyncIterator[bytes]:
    """Pull a sync ``generate_audio_stream`` one chunk at a time (G7).

    ``text`` is the ``Run.text`` verbatim: ``build_runs`` already applies the
    double-space pad, so nothing is re-padded here (G5). Each chunk becomes
    int16 PCM; the base service stamps it into a ``TTSAudioRawFrame``
    (resampling if the sample rates differ).
    """
    stream = model.generate_audio_stream(
        model_state=state,
        text_to_generate=text,
        max_tokens=MAX_TOKENS,
        frames_after_eos=FRAMES_AFTER_EOS,
        copy_state=True,
    )
    while True:
        chunk = await asyncio.to_thread(_sync_next, stream)
        if chunk is None:
            return
        yield _pcm16(chunk)


class PocketTTSService(TTSService):
    """Local pocket-tts TTS service for pipecat pipelines.

    Args:
        model_cache: Shared ``ModelCache`` — the only place models are
            loaded (R10); never reloaded per run.
        voicepack_index: Scanned voice-pack index used by ``build_runs``.
        default_language: Initial language (short code or full name).
        default_voice: Initial voice id (``None`` = built-in state).
        default_style: Initial style (``None`` = the voice's base).
        emoji_mode: Emoji policy handed to ``build_runs`` (G12 gate).
        expand_contractions: Contraction-expansion gate (G12).
        normalize_on: Text-normalization gate (G12).
        voices_dir: Voices directory (used by ``build_runs`` only if
            ``voicepack_index`` is ``None``; a service should provide one).
        **kwargs: Forwarded to ``TTSService`` (``sample_rate``, ``name``, ...).

    ``run_tts`` streams: audio runs are synthesized through the shared model
    (serialized per language — G7) and pauses become silence frames at the
    sink rate (G3). A run without a usable model/state yields ``ErrorFrame``
    (R14, G8) instead of raising.
    """

    def __init__(
        self,
        model_cache: ModelCache,
        voicepack_index: VoicePackIndex,
        *,
        default_language: str = "en",
        default_voice: str | None = None,
        default_style: str | None = None,
        emoji_mode: str = "describe",
        expand_contractions: bool = False,
        normalize_on: bool = True,
        voices_dir: Path | str | None = None,
        **kwargs: Any,
    ) -> None:
        # The official PocketTTSService's defaults; overridable via **kwargs.
        kwargs.setdefault("push_start_frame", True)
        kwargs.setdefault("push_stop_frames", True)
        super().__init__(**kwargs)
        self._model_cache = model_cache
        self._voicepack_index = voicepack_index
        self._default_language = default_language
        self._default_voice = default_voice
        self._default_style = default_style
        self._emoji_mode = emoji_mode
        self._expand_contractions = expand_contractions
        self._normalize_on = normalize_on
        self._voices_dir = voices_dir
        self._model_locks: dict[str, asyncio.Lock] = {}

    def can_generate_metrics(self) -> bool:
        """TTFB/usage metrics apply (synthesis happens inside ``run_tts``)."""
        return True

    def _lock_for(self, language: str | None) -> asyncio.Lock:
        """The per-language serialization lock (G7: one per model)."""
        key = language if language is not None else ""
        lock = self._model_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._model_locks[key] = lock
        return lock

    def _silence(self, ms: int, context_id: str) -> TTSAudioRawFrame:
        """int16 silence of ``ms`` milliseconds at the sink rate (G3)."""
        rate = self.sample_rate or paths.DEFAULT_SINK_RATE
        num_bytes = ms * rate // 1000 * 2
        return TTSAudioRawFrame(
            audio=b"\x00" * num_bytes, sample_rate=rate, num_channels=1, context_id=context_id
        )

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Synthesize ``text`` (markers included) into pipecat audio frames.

        Yields ``TTSAudioRawFrame`` per generated chunk and per pause; a run
        without a usable model/state yields ``ErrorFrame`` instead of raising
        (R14, G8).
        """
        first_audio = True
        try:
            await self.start_tts_usage_metrics(text)

            try:
                runs = await asyncio.to_thread(
                    build_runs,
                    text,
                    self._default_voice,
                    self._default_style,
                    self._default_language,
                    self._voices_dir,
                    self._expand_contractions,
                    self._model_cache,
                    self._voicepack_index,
                    emoji_mode=self._emoji_mode,
                    normalize_on=self._normalize_on,
                )
            except Exception as exc:  # noqa: BLE001 - G8: run construction must
                # never take the caller's task down.
                logger.error("%s: building runs failed: %s", self, exc)
                yield ErrorFrame(error=f"building runs for TTS request failed: {exc}")
                return

            for run in runs:
                if run.kind == "pause":
                    ms = run.ms
                    assert ms is not None  # guaranteed by Run.__post_init__
                    yield self._silence(ms, context_id)
                    continue

                language = run.language
                if language is None or run.state is None:
                    reason = f"no usable model or state for language {run.language!r}"
                    logger.error("%s: %s", self, reason)
                    yield ErrorFrame(error=reason)
                    continue

                try:
                    model: Any = await asyncio.to_thread(self._model_cache.get, language)
                except Exception as exc:  # noqa: BLE001 - G11/G8: a load failure
                    # is a no-usable-model for this run, never a traceback.
                    logger.error("%s: no model for %r: %s", self, run.language, exc)
                    yield ErrorFrame(
                        error=f"no model available for language {run.language!r}: {exc}"
                    )
                    continue
                if model is None:
                    reason = f"no model for language {run.language!r}"
                    logger.error("%s: %s", self, reason)
                    yield ErrorFrame(error=reason)
                    continue

                try:
                    async with self._lock_for(run.language):
                        async for frame in self._stream_audio_frames_from_iterator(
                            _audio_iterator(model, run.state, run.text),
                            in_sample_rate=model.sample_rate,
                            context_id=context_id,
                        ):
                            if first_audio:
                                first_audio = False
                                await self.stop_ttfb_metrics()
                            yield frame
                except Exception as exc:  # noqa: BLE001 - G8: transient error
                    # with a usable state: log and skip this run; stream on.
                    logger.error(
                        "%s: generating audio for %r failed; skipping run: %s",
                        self,
                        run.language,
                        exc,
                    )
        except Exception as e:  # noqa: BLE001 - G8: last line; nothing that
            # slips past the per-run handlers may escape as a traceback.
            logger.error(f"{self} exception: {e}")
            yield ErrorFrame(error=f"Unknown error occurred: {e}")
        finally:
            await self.stop_ttfb_metrics()
