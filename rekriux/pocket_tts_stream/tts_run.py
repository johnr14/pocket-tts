"""Per-run streaming executor: turns an ordered ``list[Run]`` into audio.

Consumes the runs produced by ``preprocessing.build_runs`` (T10) and yields
the resulting audio, in stream order, as 1-D float32 numpy arrays at 24 kHz
(``DEFAULT_SINK_RATE``). The CLI (T12) feeds these chunks to its WAV/PCM sink.

Each run already carries its resolved ``state``/``language``/``voice_id``/
``style``: resolution is owned by ``preprocessing.markers`` (T7), the single
source of truth (H3). This module does NOT re-resolve voice/style/language,
does NOT call ``get_state_for_audio_prompt``/``init_states``, does NOT export
``.safetensors`` sidecars (R8), and does NOT seed the RNG (the CLI seeds
exactly once — T12, D14).

Per run, in order:

- an empty / whitespace-only run is skipped (G9, defense in depth —
  ``build_runs`` already drops such buffers): no stream call, nothing yielded;
- an ``"audio"`` run is streamed through its language's model via
  ``model.generate_audio_stream(model_state=run.state, text_to_generate=run.text,
  …, copy_state=True)``. ``run.text`` is passed through UNMODIFIED: the G5
  double-space pad was already applied by ``build_runs`` — re-padding it here
  would emit four spaces and corrupt prosody. ``copy_state=True`` on every
  call so cached states are never mutated (R9);
- a ``"pause"`` run yields one silence chunk of exactly ``run.ms``
  milliseconds, ``np.zeros(ms * 24, dtype=np.float32)`` (G10). No model is
  involved, so a pause can never trigger a model load.

``model_cache.get(run.language)`` is a cache hit for well-formed runs (the
resolution loaded the model during T7/T10). If the model is unavailable
(``None``) or the run carries no usable state, the run is skipped as silence
with an ERROR log — this function never raises for an unusable run. (A
``ModelLoadError`` from a (re)load that genuinely fails still propagates to
the CLI, which maps it per G11.)

Import-light: no pocket-tts/torch import at import time. The two generation
defaults below mirror ``pocket_tts/default_parameters.py`` for the pocket-tts
release in use (3.0.2; re-declared, like ``model_cache.py`` does, because
importing the package would pull in torch): ``DEFAULT_FRAMES_AFTER_EOS =
None`` (``None`` lets the model determine the post-EOS tail itself, 1–3
frames from text length; see ``tts_model.py`` ``generate_audio_stream``) and
``MAX_TOKEN_PER_CHUNK = 50``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from .model_cache import ModelCache
from .paths import DEFAULT_SINK_RATE
from .state import Run

__all__ = ["DEFAULT_FRAMES_AFTER_EOS", "MAX_TOKEN_PER_CHUNK", "tts_run"]

logger = logging.getLogger(__name__)

# Mirrors pocket_tts/default_parameters.py (pocket-tts 3.0.2, resolved by
# uv). Re-sync when the resolved version changes.
DEFAULT_FRAMES_AFTER_EOS: int | None = None
MAX_TOKEN_PER_CHUNK: int = 50

#: Mimi decodes at a fixed 24 kHz, matching the sink rate.
_SAMPLES_PER_MS = DEFAULT_SINK_RATE // 1000  # 24


def _notify_run_done(
    callback: Callable[[int, int], None] | None,
    index: int,
    samples: int,
) -> None:
    """Call the optional per-run completion callback; a failure is logged, never raised."""
    if callback is None:
        return
    try:
        callback(index, samples)
    except Exception as exc:  # noqa: BLE001 - a callback failure must never kill the stream
        logger.error("on_run_done callback failed for run %d: %s", index, exc)


def tts_run(
    runs: list[Run],
    model_cache: ModelCache,
    *,
    frames_after_eos: int | None = DEFAULT_FRAMES_AFTER_EOS,
    max_tokens: int = MAX_TOKEN_PER_CHUNK,
    on_run_done: Callable[[int, int], None] | None = None,
) -> Iterator[np.ndarray]:
    """Yield the audio for ``runs`` in stream order (see the module docstring).

    ``frames_after_eos=None`` (the default) lets pocket-tts determine the
    post-EOS tail per chunk; ``max_tokens`` caps the latent tokens generated
    per chunk (chunk boundaries are where audio is decoded and yielded).

    ``on_run_done``, when provided, is called once per run — in stream order,
    after that run's yields have completed — with ``(run_index, total_samples)``
    (a pause is ``ms * 24`` samples, an audio run is the sum of its yielded
    chunks, a skipped run is ``0``); a callback failure is logged, never raised.
    """
    for index, run in enumerate(runs):
        emitted = 0

        if run.kind == "pause":
            if run.ms is not None:
                emitted = run.ms * _SAMPLES_PER_MS
                yield np.zeros(emitted, dtype=np.float32)
            # A pause run without ``ms`` cannot be built (Run.__post_init__);
            # if one ever arrives, keep the stream alive (emitted stays 0).
            _notify_run_done(on_run_done, index, emitted)
            continue

        # G9 (defense in depth): an empty / whitespace-only run never reaches
        # a stream call and yields nothing.
        if not run.text.strip():
            _notify_run_done(on_run_done, index, emitted)
            continue

        if run.state is None or run.language is None:
            # "No usable state": the first model load failed (T7 keeps the
            # previous language but its state is None) or the run is
            # malformed. Skip as silence — never a traceback in the stream.
            logger.error(
                "run %d has no usable model state (language=%r); skipped as silence",
                index,
                run.language,
            )
            _notify_run_done(on_run_done, index, emitted)
            continue

        # Well-formed runs are a cache hit: the resolution (T7/T10) already
        # loaded this language's model. ``ModelCache.get`` returns
        # ``object | None``; the duck-typed model surface is Any here (same
        # boundary widening as markers.py).
        model: Any = model_cache.get(run.language)
        if model is None:
            logger.error(
                "run %d has no model for language %r; skipped as silence", index, run.language
            )
            _notify_run_done(on_run_done, index, emitted)
            continue

        for chunk in model.generate_audio_stream(
            model_state=run.state,
            # G5: run.text is passed through UNMODIFIED — build_runs already
            # wrapped it in the double-space pad.
            text_to_generate=run.text,
            frames_after_eos=frames_after_eos,
            max_tokens=max_tokens,
            # R9: never mutate the cached state between runs.
            copy_state=True,
        ):
            if not isinstance(chunk, np.ndarray):
                # pocket-tts yields torch tensors; detach().cpu().numpy() is
                # the safe form on both CPU and CUDA models (plain .numpy()
                # breaks on a CUDA tensor).
                chunk = chunk.detach().cpu().numpy()
            emitted += chunk.size
            yield chunk
        _notify_run_done(on_run_done, index, emitted)
