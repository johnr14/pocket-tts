"""Silence-aware 30 s ref-audio clip helper (voice-ref plan, todo 3).

Voice-clone reference audio longer than ``MAX_REF_SECONDS`` must not consume
the model's whole conditioning budget, so it is re-conditioned on at most
``int(30 * sr)`` samples cut at the end of the last qualifying silence region
in the trailing ``SEARCH_WINDOW_S`` window (hard cut at the cap when no
silence qualifies). Upstream contract probed in todo 1 (vendored
pocket-tts 3.0.2, unpinned — full findings in
``.omo/notepads/voice-ref-30s-silence-clip/learnings.md``):

* ``get_state_for_audio_prompt`` decodes + resamples (mono, model rate) ONLY
  a ``Path`` input; a ``torch.Tensor`` bypasses both — so the hand-off must
  be a temp-file ``Path``, never a tensor.
* ``.safetensors`` sources short-circuit before any decode — never clipped.
* Without ``soundfile`` upstream decodes exactly 16-bit WAV (stdlib
  ``wave``); anything else raises ``ImportError`` — ``probe`` mirrors that
  split and raises ``_Undecodable`` when soundfile is absent.
* Upstream's own ``truncate=True`` hard-cuts mid-word with ``logger.info``
  only; we clip at this layer and never enable it.

Failure policy: every helper error degrades to the input unchanged
(warn-and-skip, mirroring the AGENTS.md postproc convention) — ``_warn_skip``
logs one plain warning per failure. A *successful* clip warns once per
source key per process via ``warn_clipped`` (module-level ``_warned_sources``
registry, the house warn-once pattern).
"""

from __future__ import annotations

import contextlib
import logging
import os
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "FRAME_MS",
    "MAX_REF_SECONDS",
    "MIN_SILENCE_MS",
    "SEARCH_WINDOW_S",
    "SILENCE_THRESHOLD_DB",
    "ClipInfo",
    "find_cut",
    "maybe_clip_source",
    "probe",
    "warn_clipped",
    "write_clipped",
]

#: Max reference-audio length handed to the model (upstream's 30 s
#: conditioning cap); the clip boundary is exactly ``int(MAX_REF_SECONDS * sr)``.
MAX_REF_SECONDS = 30

#: A frame whose RMS is below this many dBFS counts as silence.
SILENCE_THRESHOLD_DB = -40

#: RMS frame length in milliseconds (~250 frames bound any search window).
FRAME_MS = 20

#: Minimum duration of a contiguous sub-threshold run to qualify as a cut
#: region (8 x 20 ms frames at any rate).
MIN_SILENCE_MS = 150

#: Trailing window (seconds) searched for a silence region: close enough to
#: the cap to keep content, far enough before it to catch a real pause.
SEARCH_WINDOW_S = (25.0, 30.0)

#: URL-shaped ``str`` sources; any other ``str`` is a predefined voice name.
_URL_PREFIXES = ("hf://", "https://", "http://")


class _Undecodable(Exception):
    """``probe`` could not determine duration (no soundfile / unreadable)."""


@dataclass(frozen=True, slots=True)
class ClipInfo:
    """Sample counts + rate of a performed clip (``None`` when untouched)."""

    orig_n: int
    clip_n: int
    sr: int


def probe(path: str | Path) -> tuple[int, int]:
    """Return ``(frame_count, sample_rate)`` without decoding the audio.

    A 16-bit WAV goes through the stdlib ``wave`` header (the only shape
    upstream decodes without ``soundfile``); anything else — non-WAV,
    non-16-bit WAV, or a corrupt WAV header — needs ``soundfile.info`` and
    raises ``_Undecodable`` when soundfile is missing.
    """
    p = Path(path)
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as w:
                if w.getsampwidth() == 2:
                    return int(w.getnframes()), int(w.getframerate())
        except wave.Error:
            pass  # corrupt header -> let soundfile try (or fail below)
    try:
        import soundfile as sf
    except ImportError as exc:
        raise _Undecodable(f"{p}: not a 16-bit WAV and soundfile is unavailable") from exc
    info = sf.info(str(p))
    return int(info.frames), int(info.samplerate)


def _read(path: Path) -> tuple[np.ndarray, int]:
    """Decode to float32 mono in [-1, 1] (mirrors upstream ``audio_read``)."""
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as w:
                if w.getsampwidth() == 2:
                    channels = w.getnchannels()
                    sr = int(w.getframerate())
                    raw = w.readframes(w.getnframes())
                    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if channels > 1:
                        x = x.reshape(-1, channels).mean(axis=1)
                    return x, sr
        except wave.Error:
            pass
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), int(sr)


def find_cut(samples: np.ndarray, sr: int) -> int | None:
    """Silence-aware cut point for ``samples``, or ``None`` when at/under the cap.

    Frames of ``FRAME_MS`` ms starting inside ``[SEARCH_WINDOW_S[0] * sr,
    MAX_REF_SECONDS * sr)`` are classified by RMS dB; contiguous sub-threshold
    runs of >= ``MIN_SILENCE_MS`` qualify. Preference: the end of the last
    qualifying region with end <= cap, else the start of a region straddling
    the cap, else the hard cap ``int(MAX_REF_SECONDS * sr)``. The last frame
    of a window run may extend past the cap (bounded by one frame), which is
    what makes the straddle branch reachable.
    """
    x = np.asarray(samples)
    n = int(x.shape[0])
    cap = int(MAX_REF_SECONDS * sr)
    if n <= cap:
        return None
    win_start = int(SEARCH_WINDOW_S[0] * sr)
    fl = max(1, (FRAME_MS * sr) // 1000)
    min_sil = int(MIN_SILENCE_MS * sr / 1000)
    starts = np.arange(win_start, cap, fl)
    ends = np.minimum(starts + fl, n)

    meansq = np.empty(starts.size, dtype=np.float64)
    for i in range(starts.size):
        seg = x[starts[i] : ends[i]]
        meansq[i] = float(np.mean(seg.astype(np.float64) ** 2)) if seg.size else 0.0
    # Floor at -200 dBFS so all-zero (digital silence) frames compare cleanly.
    db = 20.0 * np.log10(np.maximum(np.sqrt(meansq), 1e-10))
    silent = db < SILENCE_THRESHOLD_DB

    regions: list[tuple[int, int]] = []
    i = 0
    while i < starts.size:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j + 1 < starts.size and silent[j + 1]:
            j += 1
        start_s, end_s = int(starts[i]), int(ends[j])
        if end_s - start_s >= min_sil:
            regions.append((start_s, end_s))
        i = j + 1

    if not regions:
        return cap
    for start_s, end_s in reversed(regions):
        if end_s <= cap:
            return end_s
    return regions[-1][0]


def write_clipped(samples: np.ndarray, sr: int, cut: int, dir: str | Path | None = None) -> Path:
    """Write ``samples[:cut]`` as 16-bit mono PCM WAV at the ORIGINAL ``sr``.

    The file is created in ``dir`` (system temp dir when ``None``) with a
    ``voice_clip_`` prefix; the caller owns deletion.
    """
    data = np.asarray(samples, dtype=np.float32)[:cut]
    pcm = np.clip(np.rint(data * 32768.0), -32768.0, 32767.0).astype(np.int16)
    fd, name = tempfile.mkstemp(prefix="voice_clip_", suffix=".wav", dir=dir)
    os.close(fd)
    try:
        with wave.open(name, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(int(sr))
            w.writeframes(pcm.tobytes())
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(name)
        raise
    return Path(name)


def _warn_skip(source: object, exc: Exception) -> None:
    """Warn-and-skip hook: one plain warning per failed probe/decode attempt."""
    logger.warning("ref-audio clip skipped for %r: %s", source, exc)


#: Warn-once registry: source keys already warned about in this process.
_warned_sources: set[object] = set()

_CLIP_WARN = "voice ref %r is %d samples (%.1fs); clipped to %d samples (%.1fs) at nearest silence"


def warn_clipped(source_key: str | Path, orig_n: int, clip_n: int, sr: int) -> None:
    """Warn once per ``source_key`` per process about a performed clip.

    ``MarkerResolver._load`` calls this only when ``maybe_clip_source``
    returned a ``ClipInfo``; the key is the ORIGINAL source string, so a
    later reload of the same voice stays silent even when its cached state
    was LRU-evicted. Never raises, never blocks.
    """
    if source_key in _warned_sources:
        return
    _warned_sources.add(source_key)
    logger.warning(_CLIP_WARN, source_key, orig_n, orig_n / sr, clip_n, clip_n / sr)


def _is_path_shaped(source: str) -> bool:
    """Whether a non-URL ``str`` source is a filesystem path, not a predefined name.

    Mirrors ``markers._is_source`` conceptually (kept self-contained): a path
    separator anywhere, or any file suffix (``.wav``/``.mp3``/...), makes it
    path-shaped; bare predefined names like ``"alba"`` have neither.
    """
    if "/" in source or "\\" in source:
        return True
    return Path(source).suffix != ""


def maybe_clip_source(source: str | Path) -> tuple[str | Path, ClipInfo | None]:
    """Clip a >30 s audio source at a silence boundary; otherwise pass through.

    ``(source, None)`` — the ORIGINAL object, identity-preserved — comes back
    for bare predefined-name strs, ``.safetensors`` sources, refs at or under
    the cap, and on ANY helper failure. Path-shaped strs (``--voice
    /path/x.wav`` reaches the helper as a raw str) are treated as local files
    and clipped; when untouched the ORIGINAL str comes back, never a
    re-wrapped Path. Long audio returns ``(temp_path,
    ClipInfo(orig_n, clip_n, sr))`` where ``temp_path`` is a 16-bit mono WAV
    the caller must delete after use.
    """
    if (
        isinstance(source, str)
        and not source.startswith(_URL_PREFIXES)
        and not _is_path_shaped(source)
    ):
        return source, None
    path = source if isinstance(source, Path) else Path(str(source))
    if path.suffix.lower() == ".safetensors":
        return source, None
    try:
        n, probe_sr = probe(path)
        if n <= int(MAX_REF_SECONDS * probe_sr):
            return source, None
        samples, sr = _read(path)
        cut = find_cut(samples, sr)
        if cut is None:
            return source, None
        tmp = write_clipped(samples, sr, cut)
    except Exception as exc:  # noqa: BLE001
        _warn_skip(source, exc)
        return source, None
    return tmp, ClipInfo(orig_n=n, clip_n=cut, sr=sr)
