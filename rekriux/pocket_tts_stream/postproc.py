"""Optional DSP post-processing core: a length-preserving mono chunk chain.

``process_chunk`` runs one mono float chunk through the enabled stages of
``PostprocConfig`` — DC block -> high-pass (60-80 Hz) -> slew-limited RMS
leveling -> tanh soft clip -> peak limiter — and returns exactly as many
samples as it received (the sinks rely on 1:1 chunk lengths). Every stage is
a causal per-sample recurrence whose entire memory lives in scalar fields of
``PostprocState``, so feeding the same samples as many small chunks and as
one concatenated array within a run produces identical output (granularity
invariance): the postproc wrapper can wrap either executor's yield site
without changing the audio.

``PostprocState`` is cheap to build per run; instantiate a fresh one (or call
``reset()``) at every run boundary so filter memory and gains never leak
across runs. Exact-zero input stays exactly zero through the whole chain and
can never produce NaN: the envelope is floored, silence holds the leveler at
unity gain, and the limiter's divide is guarded.

``upmix_dual`` / ``upmix_haas`` widen a mono chunk to an ``(N, 2)`` pair.
``OFFLINE_STAGES`` is the plugin seam for whole-run offline stages; the
registered stage names map to their optional package in
``OFFLINE_STAGE_DEPS`` (the ``postproc`` extra: ``pyloudnorm`` for the
loudness baseline, ``deepfilternet`` for the neural ``deepfilter`` stage).

numpy-only: filters are hand-rolled one-pole / RBJ biquad recurrences — no
scipy, no new dependencies (numpy is already available to the pipeline).
"""

from __future__ import annotations

import collections
import functools
import importlib.metadata
import importlib.util
import math
import re
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .paths import DEFAULT_SINK_RATE

__all__ = [
    "OFFLINE_STAGES",
    "OFFLINE_STAGE_DEPS",
    "PostprocConfig",
    "PostprocState",
    "deepfilter_run",
    "loudness_run",
    "process_chunk",
    "upmix_dual",
    "upmix_haas",
]

#: Hand-rolled filters run at the sink rate (24 kHz mono float32 pipeline).
_SAMPLE_RATE: int = DEFAULT_SINK_RATE

#: Block length for the vectorized one-pole recursion; bounds the ``coef**-k``
#: growth inside one block (needs ``tau * fs >= ~64`` for float64 headroom).
_BLOCK: int = 512

#: Mean-square floor (~-60 dBFS): under it the leveler holds unity gain, so
#: silence pauses can never crank the gain up before the next speech onset.
_LEVEL_SILENCE_FLOOR: float = 1e-6

#: DC blocker pole frequency (Hz): kills DC/off-rumble below ~12 Hz.
_DC_BLOCK_HZ: float = 10.0


@dataclass(frozen=True, slots=True)
class PostprocConfig:
    """Per-stage switches + parameters; every stage enables independently.

    Stage flags: ``dcblock``, ``hpf``, ``level``, ``clip``, ``limit`` (all ON
    by default). Stage parameters: ``hpf_cutoff_hz`` is clamped to the
    60-80 Hz band the plan prescribes; leveling targets ``target_rms`` with
    the gain confined to ``[-max_cut_db, +max_boost_db]`` and eased by a
    one-pole follower whose time constant is the gain span divided by
    ``level_slew_db_per_s``; ``clip_drive`` shapes the tanh soft clipper
    (unity small-signal gain, ``1/drive`` peak); the limiter keeps peaks
    under ``limit_ceiling_db`` with instantaneous attack and a
    ``limit_release_db_per_s`` release.
    """

    dcblock: bool = True
    hpf: bool = True
    level: bool = True
    clip: bool = True
    limit: bool = True
    hpf_cutoff_hz: float = 70.0
    hpf_q: float = 0.7071067811865476
    target_rms: float = 0.10
    max_boost_db: float = 12.0
    max_cut_db: float = 6.0
    level_slew_db_per_s: float = 20.0
    level_tau_ms: float = 25.0
    clip_drive: float = 2.0
    limit_ceiling_db: float = -1.0
    limit_release_db_per_s: float = 12.0

    def __post_init__(self) -> None:
        if not 60.0 <= self.hpf_cutoff_hz <= 80.0:
            raise ValueError(f"hpf_cutoff_hz must be within 60-80 Hz, got {self.hpf_cutoff_hz}")
        for name in ("hpf_q", "target_rms", "clip_drive"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        for name in ("max_boost_db", "max_cut_db"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        for name in ("level_slew_db_per_s", "level_tau_ms", "limit_release_db_per_s"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")


@dataclass(slots=True)
class PostprocState:
    """Mutable per-run DSP state: filter memory + envelope and gain followers.

    Carry ONE state across all chunks of a run; build a fresh instance (or
    call ``reset()``) at a run boundary. Holding ``config`` means
    ``process_chunk(chunk, state)`` needs no extra plumbing.
    """

    config: PostprocConfig = field(default_factory=PostprocConfig)
    dc_x1: float = 0.0
    dc_y1: float = 0.0
    bq_x1: float = 0.0
    bq_x2: float = 0.0
    bq_y1: float = 0.0
    bq_y2: float = 0.0
    env: float = 0.0
    level_gain: float = 1.0
    limit_gain: float = 1.0

    def reset(self) -> None:
        """Zero filter/envelope memory and restore unity gains (run boundary)."""
        self.dc_x1 = 0.0
        self.dc_y1 = 0.0
        self.bq_x1 = 0.0
        self.bq_x2 = 0.0
        self.bq_y1 = 0.0
        self.bq_y2 = 0.0
        self.env = 0.0
        self.level_gain = 1.0
        self.limit_gain = 1.0


def process_chunk(chunk: np.ndarray, state: PostprocState) -> np.ndarray:
    """Run the enabled stages over one mono chunk; returns float32, same length.

    Chain (in order): DC block -> high-pass -> slew-limited RMS leveling ->
    tanh soft clip -> peak limiter. Internals compute in float64; the result
    is cast back to float32 (the sink dtype). Raises ``ValueError`` for a
    non-1-D or empty chunk.
    """
    cfg = state.config
    x = np.asarray(chunk)
    if x.ndim != 1:
        raise ValueError(f"process_chunk expects a 1-D mono chunk, got shape {x.shape}")
    if x.size == 0:
        raise ValueError("process_chunk expects a non-empty chunk, got 0 samples")
    y = x.astype(np.float64)
    if cfg.dcblock:
        y = _dc_block(y, state)
    if cfg.hpf:
        y = _highpass(y, state)
    if cfg.level:
        y = _level(y, state)
    if cfg.clip:
        y = np.tanh(cfg.clip_drive * y) / cfg.clip_drive
    if cfg.limit:
        y = _limit(y, state)
    return y.astype(np.float32)


def _dc_block(x: np.ndarray, state: PostprocState) -> np.ndarray:
    """First-order DC blocker ``y[n] = g*(x[n]-x[n-1]) + R*y[n-1]`` (unity at Nyquist)."""
    r = 1.0 - 2.0 * math.pi * _DC_BLOCK_HZ / _SAMPLE_RATE
    g = (1.0 + r) / 2.0
    x1 = state.dc_x1
    y1 = state.dc_y1
    out = np.empty(x.size, dtype=np.float64)
    for n, xn in enumerate(x.tolist()):
        y1 = g * (xn - x1) + r * y1
        out[n] = y1
        x1 = xn
    state.dc_x1 = x1
    state.dc_y1 = y1
    return out


def _highpass(x: np.ndarray, state: PostprocState) -> np.ndarray:
    """RBJ 2nd-order Butterworth high-pass biquad, direct-form-1, per sample."""
    cfg = state.config
    w0 = 2.0 * math.pi * cfg.hpf_cutoff_hz / _SAMPLE_RATE
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * cfg.hpf_q)
    a0 = 1.0 + alpha
    half = (1.0 + cw) / 2.0
    b0 = half / a0
    b1 = -2.0 * half / a0
    b2 = half / a0
    a1 = -2.0 * cw / a0
    a2 = (1.0 - alpha) / a0
    x1 = state.bq_x1
    x2 = state.bq_x2
    y1 = state.bq_y1
    y2 = state.bq_y2
    out = np.empty(x.size, dtype=np.float64)
    for n, xn in enumerate(x.tolist()):
        y0 = b0 * xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        out[n] = y0
        x2 = x1
        x1 = xn
        y2 = y1
        y1 = y0
    state.bq_x1 = x1
    state.bq_x2 = x2
    state.bq_y1 = y1
    state.bq_y2 = y2
    return out


def _level(x: np.ndarray, state: PostprocState) -> np.ndarray:
    """Slew-limited RMS leveling; silence (under the floor) holds unity gain.

    A per-sample one-pole envelope tracks mean square; the target gain is
    ``target_rms / rms`` clipped to the configured span, and the applied gain
    follows the target with a one-pole follower (exponential slew, tau =
    gain span / ``level_slew_db_per_s``). Both recurrences are causal per
    sample, so the result is chunk-granularity invariant.
    """
    cfg = state.config
    fs = _SAMPLE_RATE
    env = _one_pole(x * x, state.env, math.exp(-1.0 / (cfg.level_tau_ms * 1e-3 * fs)))
    state.env = float(env[-1])
    gmin = 10.0 ** (-cfg.max_cut_db / 20.0)
    gmax = 10.0 ** (cfg.max_boost_db / 20.0)
    rms = np.sqrt(np.maximum(env, 1e-20))
    target = np.where(env > _LEVEL_SILENCE_FLOOR, np.clip(cfg.target_rms / rms, gmin, gmax), 1.0)
    tau_s = (cfg.max_boost_db + cfg.max_cut_db) / cfg.level_slew_db_per_s
    gain = _one_pole(target, state.level_gain, math.exp(-1.0 / (tau_s * fs)))
    state.level_gain = float(gain[-1])
    return x * gain


def _limit(x: np.ndarray, state: PostprocState) -> np.ndarray:
    """Peak limiter: instant attack, slew-limited release, never over ceiling.

    ``g[n] = min(req[n], rel*g[n-1])`` with ``req[n] = ceiling/|x[n]|`` capped
    at 1. The single-sided recurrence unfolds exactly as a weighted running
    minimum, so any chunk length costs O(1) Python overhead and the result
    stays chunk-granularity invariant. ``g`` is bounded by ``req[n] <= 1``.
    """
    cfg = state.config
    ceiling = 10.0 ** (cfg.limit_ceiling_db / 20.0)
    rel = 10.0 ** (cfg.limit_release_db_per_s / (20.0 * _SAMPLE_RATE))
    req = np.minimum(1.0, ceiling / np.maximum(np.abs(x), 1e-12))
    n = x.size
    seeded = np.empty(n + 1, dtype=np.float64)
    seeded[0] = rel * state.limit_gain
    seeded[1:] = req * rel ** -np.arange(n, dtype=np.float64)
    g = rel ** np.arange(n, dtype=np.float64) * np.minimum.accumulate(seeded)[1:]
    state.limit_gain = float(g[-1])
    return x * g


def _one_pole(u: np.ndarray, state: float, coef: float) -> np.ndarray:
    """Exact vectorized first-order IIR: ``y[n] = coef*y[n-1] + (1-coef)*u[n]``.

    The scalar recurrence is unfolded per block of ``_BLOCK`` via the closed
    form ``y[n] = coef**(n+1)*y_prev + (1-coef)*sum(coef**(n-j)*u[j])``,
    evaluated with one cumsum per block. Block splits are chunk-relative, so
    the per-sample math is identical across chunk granularities (float64
    keeps the reassociation error around 1e-16). ``state`` is ``y[-1]``.
    """
    n = u.size
    out = np.empty(n, dtype=np.float64)
    k = np.arange(_BLOCK, dtype=np.float64)
    down = coef**k
    up = coef**-k
    rise = coef ** (k + 1.0)
    prev = state
    for s in range(0, n, _BLOCK):
        seg = u[s : s + _BLOCK]
        m = seg.size
        acc = np.cumsum(up[:m] * seg)
        out[s : s + m] = rise[:m] * prev + (1.0 - coef) * down[:m] * acc
        prev = out[s + m - 1]
    return out


def upmix_dual(chunk: np.ndarray) -> np.ndarray:
    """Dual-mono upmix: return an ``(N, 2)`` float32 pair of the same samples."""
    mono = np.asarray(chunk, dtype=np.float32)
    if mono.ndim != 1:
        raise ValueError(f"upmix_dual expects a 1-D mono chunk, got shape {mono.shape}")
    if mono.size == 0:
        raise ValueError("upmix_dual expects a non-empty chunk, got 0 samples")
    return np.stack((mono, mono), axis=1)


def upmix_haas(
    chunk: np.ndarray, delay_ms: float = 12.0, attenuation_db: float = -3.0
) -> np.ndarray:
    """Haas-widened upmix: left = dry, right = delayed + attenuated copy.

    ``delay_ms`` is ms-scale (default 12 ms -> 288 samples at 24 kHz) and
    ``attenuation_db`` scales the delayed channel (default -3 dB). Returns an
    ``(N, 2)`` float32 array; the first ``delay`` right samples are zero, so
    the sample count is preserved exactly.
    """
    mono = np.asarray(chunk, dtype=np.float32)
    if mono.ndim != 1:
        raise ValueError(f"upmix_haas expects a 1-D mono chunk, got shape {mono.shape}")
    if mono.size == 0:
        raise ValueError("upmix_haas expects a non-empty chunk, got 0 samples")
    if delay_ms <= 0.0:
        raise ValueError(f"delay_ms must be > 0, got {delay_ms}")
    delay = round(delay_ms * _SAMPLE_RATE / 1000.0)
    att = 10.0 ** (attenuation_db / 20.0)
    right = np.zeros(mono.size, dtype=np.float32)
    right[delay:] = att * mono[: mono.size - delay].astype(np.float64)
    return np.stack((mono, right), axis=1)


# Offline stage registry (plugin seam for whole-run offline stages). Hook
# contract, one entry per key:
#
#   stage name -> callable(run_float32_audio, sample_rate, **kwargs) -> np.ndarray
#
#   * ``run_float32_audio``: a whole run's 1-D float32 mono audio at 24 kHz;
#   * ``sample_rate``: int Hz (always DEFAULT_SINK_RATE today);
#   * returns a 1-D np.ndarray — offline stages MAY change length (resample /
#     trim), unlike ``process_chunk`` which is strictly length-preserving;
#   * stages must be pure (no global state) and are looked up by name; an
#     unknown name is a ``KeyError`` at the call site.
#
# LENGTH caveat: subtitles are timed from the per-run sample counts the
# executors report PRE-postproc (``on_run_done``), so a length-changing stage
# desynchronizes every later cue. A stage that changes length therefore needs
# the subtitle contract revisited first; every stage registered today is
# gain-only and preserves length exactly.
OFFLINE_STAGES: dict[str, Callable[..., np.ndarray]] = {}

#: Registered offline stage -> the optional package it needs. The CLI probes
#: these at dispatch (warn-and-skip on a missing package, naming it); a stage
#: absent from the map is treated as dependency-free.
OFFLINE_STAGE_DEPS: dict[str, str] = {}


def loudness_run(
    run_audio: np.ndarray, sample_rate: int, target_lufs: float = -16.0, peak_dbtp: float = -1.0
) -> np.ndarray:
    """Offline loudness baseline: normalize a whole run to ``target_lufs`` LUFS.

    Measures the run's integrated loudness (ITU-R BS.1770 gating, via the
    optional ``pyloudnorm`` package) and applies ONE uniform gain to reach
    ``target_lufs``; if that gain lifts the sample peak over ``peak_dbtp``
    dBTP, a second uniform gain clamps it to the ceiling. Sample peak, not
    true peak — no oversampling, the standard cheap proxy. Gain-only, so the
    output is strictly length-preserving (see the registry's LENGTH caveat).

    A run whose loudness cannot be measured is returned UNCHANGED: silence
    (absolute gate keeps every block out — pyloudnorm reports ``-inf``) and a
    run shorter than the 0.4 s gating block (pyloudnorm raises) have nothing
    to normalize against, and inventing a gain for them would pump the noise
    floor. Raises ``ValueError`` for a non-1-D or empty run.
    """
    import pyloudnorm as pyln  # optional extra ('postproc'); imported lazily

    x = np.asarray(run_audio)
    if x.ndim != 1:
        raise ValueError(f"loudness_run expects a 1-D mono run, got shape {x.shape}")
    if x.size == 0:
        raise ValueError("loudness_run expects a non-empty run, got 0 samples")
    data = x.astype(np.float64)
    meter = pyln.Meter(sample_rate)
    try:
        measured = meter.integrated_loudness(data)
    except ValueError:
        # Shorter than the gating block: unmeasurable, not an error for us.
        return x.astype(np.float32)
    if not np.isfinite(measured):
        return x.astype(np.float32)
    y = data * 10.0 ** ((target_lufs - measured) / 20.0)
    ceiling = 10.0 ** (peak_dbtp / 20.0)
    peak = float(np.max(np.abs(y)))
    if peak > ceiling:
        y *= ceiling / peak
    return y.astype(np.float32)


#: DeepFilterNet operates full-band at 48 kHz (``df_state.sr()``; STFT
#: fft 960 / hop 480). The 24 kHz pipeline rate is exact 1/2, so the
#: round trip is a clean 2x up + decimate.
_DF_SR: int = 48_000


def _ensure_torchaudio_backend_stub() -> None:
    """Stub ``torchaudio.backend.common`` when torchaudio>=2.9 removed it.

    deepfilternet 0.5.6's ``df.io`` does ``from torchaudio.backend.common
    import AudioMetaData`` at module level, but torchaudio>=2.9 deleted the
    whole ``backend`` package — so ``import df`` fails on current builds
    (upstream stale-metadata issue, same class as the old fsolve shim).
    ``AudioMetaData`` is only used for file annotations and ``load_audio``
    (which the in-memory tensor path never calls), so a namedtuple with the
    documented fields unblocks the import without changing behavior.

    Idempotent: a no-op once the real module or the stub is in
    ``sys.modules``. Gated on the installed torchaudio's version metadata so
    the common path never imports torchaudio (and its torch dependency) at
    postproc import time; when torchaudio is absent or its version cannot be
    parsed, nothing is stubbed and ``df``'s own import failure decides the
    stage's fate (the CLI's warn-and-skip).
    """
    if "torchaudio.backend.common" in sys.modules:
        return
    try:
        version = importlib.metadata.version("torchaudio")
    except importlib.metadata.PackageNotFoundError:
        return
    match = re.match(r"(\d+)\.(\d+)", version)
    if match is None or (int(match[1]), int(match[2])) < (2, 9):
        return  # torchaudio < 2.9 (or an unparseable version): the real module decides
    backend: Any = types.ModuleType("torchaudio.backend")
    common: Any = types.ModuleType("torchaudio.backend.common")
    common.AudioMetaData = collections.namedtuple(
        "AudioMetaData",
        ["sample_rate", "num_frames", "num_channels", "bits_per_sample", "encoding"],
    )
    backend.common = common
    sys.modules["torchaudio.backend"] = backend
    sys.modules["torchaudio.backend.common"] = common
    torchaudio_mod: Any = sys.modules.get("torchaudio")
    if torchaudio_mod is not None:  # torchaudio imported first: keep the attribute chain intact
        torchaudio_mod.backend = backend


_ensure_torchaudio_backend_stub()

#: Anti-alias low-pass for the 48k -> 24k decimation: Hamming-windowed sinc
#: taps, cutoff 11 kHz (just under the target Nyquist; the 24 kHz source is
#: bandlimited to 12 kHz by Nyquist, so only DF's high-band output needs
#: rejecting). Odd length -> center-aligned, zero-phase at the 48k grid.
_DF_DECIM_TAPS: int = 63


@functools.cache
def _deepfilter_model() -> tuple[Any, Any]:
    """The DeepFilterNet model + its STFT state, loaded once per process.

    ``init_df`` reloads the checkpoint on every call, and per-run dispatch
    calls the stage once per run — so the pair is cached (the same trick
    the previous resemble stage relied on upstream). ``Any`` is deliberate:
    the objects come from the optional ``deepfilternet`` package, imported
    lazily below the CLI's own dep probe. Device is forced to CPU (the
    CPU-first house rule; upstream's CUDA path is broken for in-memory
    tensors anyway — df.analysis calls ``audio.numpy()``).
    """
    from df.enhance import init_df  # optional extra ('postproc'); imported lazily

    model, df_state, _ = init_df(log_file=None)
    model.to("cpu")
    return model, df_state


def _linear_resample_2x(x: np.ndarray, factor: int) -> np.ndarray:
    """Upsample by an integer factor with linear interpolation (edge hold).

    Even output samples are the input samples; each in-between sample is the
    midpoint of its neighbors (the final hold repeats the last sample). Good
    enough for the 24k -> 48k hop because the source is bandlimited to the
    24k Nyquist already and linear interpolation only attenuates highs.
    """
    n = x.size
    up = np.empty(factor * n, dtype=x.dtype)
    for i in range(factor):
        step = up[i::factor]
        step[: n - 1] = x[:-1] + (i / factor) * (x[1:] - x[:-1])
        step[n - 1] = x[-1]
    return up


def _decimate_2x_with_antialias(x: np.ndarray) -> np.ndarray:
    """Hamming-windowed sinc low-pass, then stride-2 decimation.

    The sinc is designed at 48 kHz with an 11 kHz cutoff and sum-normalized
    for unity DC; reflect-padding (``(taps-1)//2``) + ``mode="valid"`` keeps
    the output zero-phase and the same length, so the even-index stride
    lands exactly on the original 24 kHz sample grid.
    """
    k = np.arange(_DF_DECIM_TAPS) - (_DF_DECIM_TAPS - 1) / 2
    h = np.sinc(2.0 * 11_000.0 / _DF_SR * k) * np.hamming(_DF_DECIM_TAPS)
    h /= h.sum()
    half = (_DF_DECIM_TAPS - 1) // 2
    lowpassed = np.convolve(np.pad(x, (half, half), mode="reflect"), h, mode="valid")
    return lowpassed[::2]


def deepfilter_run(run_audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Offline neural stage: DeepFilterNet speech enhancement on a whole run.

    Lazy-imports the optional ``df`` package (the ``postproc`` extra's
    ``deepfilternet``) at call time — the CLI probes the same import at
    dispatch and warns-and-skips the stage when it fails. The run arrives
    at the 24 kHz sink rate (the registry's contract) and is linearly
    interpolated to the model's 48 kHz full-band rate; ``df.enhance.enhance``
    then denoises it (DeepFilterNet2 weights, package defaults). The
    package's real-time STFT implementation delays the signal by
    ``fft_size - hop`` = 480 samples; ``pad=True`` makes the package pad and
    trim the output back to the input length, compensating that delay. The
    enhanced audio is low-passed (63-tap Hamming sinc at 11 kHz, the
    documented anti-alias) and decimated back to ``sample_rate``, then
    padded/trimmed to the input length as a final contract enforcement —
    the stage is strictly length-preserving (the registry's LENGTH caveat:
    subtitles are timed from pre-postproc sample counts).

    The model + STFT state are loaded once per process (``init_df`` reloads
    per call, so the pair is cached — see ``_deepfilter_model``). Requires
    the 24 kHz pipeline rate; anything else is a ``ValueError``. Raises
    ``ValueError`` for a non-1-D or empty run too.
    """
    x = np.asarray(run_audio)
    if x.ndim != 1:
        raise ValueError(f"deepfilter_run expects a 1-D mono run, got shape {x.shape}")
    if x.size == 0:
        raise ValueError("deepfilter_run expects a non-empty run, got 0 samples")
    if sample_rate != _SAMPLE_RATE:
        raise ValueError(f"deepfilter_run expects the 24 kHz sink rate, got {sample_rate} Hz")

    _ensure_torchaudio_backend_stub()  # idempotent; also applied at module import
    model, df_state = _deepfilter_model()
    import torch  # a deepfilternet dependency; imported lazily
    from df.enhance import enhance  # optional extra ('postproc'); imported lazily

    up = _linear_resample_2x(x, 2)
    out = enhance(model, df_state, torch.from_numpy(np.stack([up])), pad=True)
    enhanced = out.detach().cpu().numpy()[0].astype(np.float32)
    down = _decimate_2x_with_antialias(enhanced)
    if down.size < x.size:
        down = np.pad(down, (0, x.size - down.size))
    return down[: x.size].astype(np.float32)


OFFLINE_STAGES["loudness"] = loudness_run
OFFLINE_STAGE_DEPS["loudness"] = "pyloudnorm"
OFFLINE_STAGES["deepfilter"] = deepfilter_run
OFFLINE_STAGE_DEPS["deepfilter"] = "df"
