"""Realtime-safe pipecat DSP post-processor: mono ``TTSAudioRawFrame`` chain.

``TtsDspProcessor`` is a pipecat ``FrameProcessor`` that sits between the TTS
service and the transport/sink and applies the realtime DSP chain from
``postproc.process_chunk`` (DC block -> high-pass -> slew-limited RMS
leveling -> tanh soft clip -> peak limiter) to every ``TTSAudioRawFrame``.
It is the pipecat sibling of the CLI sink wrapper with everything a realtime
transport cannot afford removed:

- NO offline / neural stages: ``OFFLINE_STAGES`` buffer a whole run and may
  load models or packages — from_preset("best") warn-and-skips them, one
  warning per skipped stage, because the pipecat transport is realtime.
- NO stereo: the pipecat path is mono-only (the transport owns the channel
  count; see examples/pipecat_pipeline.py). A frame with
  ``num_channels != 1`` is refused with an upstream ``ErrorFrame`` and is
  never emitted downstream; the pipeline keeps running.

Conversion follows the ``_pcm16`` convention in server.py: int16 PCM bytes
-> float in [-1, 1] (divide by 32767) -> DSP -> back to int16 with
``np.rint`` (a no-op chain then round-trips int16 values exactly, which
truncation cannot guarantee). The frame's ``sample_rate``/``num_channels``
/``context_id`` metadata are copied untouched — the chain is tuned for the
24 kHz sink rate and never resamples.

State / utterance boundary: the CLI wrapper resets ``PostprocState`` at
every synthesis-run boundary (``on_run_done``). The frame stream exposes no
per-run boundary, so the processor resets state on the boundary signals it
does carry: a ``TTSStartedFrame`` (the service wraps each ``run_tts``
emission in Started/Stopped frames) or a change of the frames'
``context_id`` (server.py stamps every frame of one ``run_tts`` call with
the same context id). If a pipeline emits neither, filter memory persists
across chunks — still per-processor, never shared globally.

Frames are processed synchronously in direct mode (no internal queue): the
whole chain is a bounded per-frame pass, budgeted < 5 ms per frame in
tests — comfortably under a frame's duration (e.g. 1024 samples = 42.7 ms
at 24 kHz), so it never builds a backlog.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from pipecat.frames.frames import Frame, TTSAudioRawFrame, TTSStartedFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from .postproc import OFFLINE_STAGE_DEPS, PostprocConfig, PostprocState, process_chunk

__all__ = ["TtsDspProcessor"]

logger = logging.getLogger(__name__)

#: Preset names accepted by ``from_preset`` (mirrors the CLI's --best/--best-fast).
_PRESETS: tuple[str, ...] = ("best", "best-fast")


class TtsDspProcessor(FrameProcessor):
    """Realtime mono DSP post-processing for ``TTSAudioRawFrame`` streams.

    Every audio frame goes through ``process_chunk`` (the realtime-safe DSP
    stages of ``PostprocConfig``) and is re-emitted downstream with its
    metadata untouched; every other frame is forwarded as-is. Non-mono
    frames are refused with an upstream ``ErrorFrame``. Runs in direct
    mode: frames are processed inline in the producer's push path (the
    return value of ``process_frame`` is unused by pipecat).

    Args:
        config: DSP configuration; ``None`` applies the default chain
            (every stage on). Pass a ``PostprocConfig`` to customize — a
            config with every stage flag off is a pure passthrough.
        **kwargs: Forwarded to ``FrameProcessor`` (``name``, ``metrics``, ...).
    """

    def __init__(self, *, config: PostprocConfig | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("name", "tts-dsp")
        super().__init__(enable_direct_mode=True, **kwargs)
        self._config = config if config is not None else PostprocConfig()
        self._state = PostprocState(config=self._config)
        self._context_id: str | None = None

    @classmethod
    def from_preset(cls, preset: str, **kwargs: Any) -> TtsDspProcessor:
        """Build a processor from a postproc preset name, realtime subset only.

        ``"best"`` and ``"best-fast"`` both enable the full DSP chain; the
        offline/neural stages the ``best`` preset adds on the CLI are
        warn-and-skipped here (the transport is realtime — no model loads,
        no whole-run buffering in the frame path). Unknown names raise
        ``ValueError`` at construction.

        Args:
            preset: Preset name (``"best"`` or ``"best-fast"``).
            **kwargs: Forwarded to ``TtsDspProcessor`` (``name``, ...).
        """
        if preset not in _PRESETS:
            raise ValueError(
                f"unknown postproc preset {preset!r}; expected one of: {', '.join(_PRESETS)}"
            )
        processor = cls(**kwargs)
        if preset == "best":
            for stage, package in OFFLINE_STAGE_DEPS.items():
                logger.warning(
                    "%s: preset 'best' skips the offline stage %r (needs %s); "
                    "the pipecat transport is realtime, so only DSP stages run",
                    processor,
                    stage,
                    package,
                )
        return processor

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame):
            await self._process_audio(frame, direction)
        else:
            if isinstance(frame, TTSStartedFrame):
                # New utterance: fresh DSP memory (mirrors the CLI's per-run
                # reset; run_tts wraps every emission in Started/Stopped).
                self._reset()
            await self.push_frame(frame, direction)

    def _reset(self) -> None:
        """Zero filter/envelope memory at an utterance boundary."""
        self._state.reset()

    async def _process_audio(self, frame: TTSAudioRawFrame, direction: FrameDirection) -> None:
        """Apply the DSP chain to one mono frame; push the processed frame."""
        if frame.num_channels != 1:
            await self.push_error(
                error_msg=(
                    f"{self}: refusing TTS audio frame with {frame.num_channels} channels; "
                    "the pipecat postproc path is mono-only"
                )
            )
            return
        if not frame.audio:
            # Empty frame (e.g. a 0 ms pause): nothing to process, forward as-is.
            await self.push_frame(frame, direction)
            return
        if frame.context_id != self._context_id:
            self._reset()
            self._context_id = frame.context_id
        mono = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32) / 32767.0
        processed = np.clip(process_chunk(mono, self._state), -1.0, 1.0)
        await self.push_frame(
            TTSAudioRawFrame(
                audio=np.rint(processed * 32767.0).astype(np.int16).tobytes(),
                sample_rate=frame.sample_rate,
                num_channels=frame.num_channels,
                context_id=frame.context_id,
            ),
            direction,
        )
