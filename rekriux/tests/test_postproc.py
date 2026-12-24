"""Tests for ``pocket_tts_stream.postproc`` (postproc DSP core, T1).

Covers the plan's acceptance list: HPF sine-sweep attenuation, DC removal
below 1e-4, zero-input no-NaN / exact-zero passthrough, Haas + dual upmix
shapes, length preservation, granularity invariance (many small chunks vs
one concatenated array within a run), and the failure paths (0-length and
2-D chunks raise ValueError). Fully offline: numpy-only DSP, no model.

## MOCKS
None — every test drives the real DSP surface with synthetic numpy signals.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# Same bootstrap shim as the other test modules (a no-op once conftest runs).
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from pocket_tts_stream.postproc import (
    OFFLINE_STAGE_DEPS,
    OFFLINE_STAGES,
    PostprocConfig,
    PostprocState,
    _one_pole,
    process_chunk,
    upmix_dual,
    upmix_haas,
)

_FS = 24000


def _state(**overrides: Any) -> PostprocState:
    """A fresh run state over ``PostprocConfig(**overrides)``."""
    return PostprocState(config=PostprocConfig(**overrides))


def _filter_only() -> PostprocState:
    """State with only dcblock + hpf enabled (level/clip/limit off)."""
    return _state(level=False, clip=False, limit=False)


def _chirp(f0: float, f1: float, seconds: float) -> np.ndarray:
    """Linear sine sweep f0 -> f1 Hz over ``seconds`` (float32 mono)."""
    n = int(seconds * _FS)
    t = np.arange(n) / _FS
    freq = f0 + (f1 - f0) * t / seconds
    phase = 2.0 * math.pi * np.cumsum(freq) / _FS
    return np.sin(phase).astype(np.float32)


def _band_db(out: np.ndarray, ref: np.ndarray, lo: float, hi: float) -> float:
    """Band energy ratio (dB) of ``out`` vs ``ref`` over [lo, hi) Hz."""

    def energy(sig: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(sig.astype(np.float64))) ** 2
        freqs = np.fft.rfftfreq(sig.size, 1.0 / _FS)
        return float(spec[(freqs >= lo) & (freqs < hi)].sum())

    return 10.0 * math.log10(energy(out) / energy(ref))


def _sine(amp: float, hz: float, seconds: float) -> np.ndarray:
    """A float32 sine of ``amp`` peak amplitude at ``hz``."""
    n = int(seconds * _FS)
    t = np.arange(n) / _FS
    return (amp * np.sin(2.0 * math.pi * hz * t)).astype(np.float32)


def _rms(sig: np.ndarray) -> float:
    return float(np.sqrt(np.mean(sig.astype(np.float64) ** 2)))


# --- HPF: sine-sweep attenuation ------------------------------------------------


def test_hpf_attenuates_low_band_of_sine_sweep() -> None:
    # Given a 20 Hz -> 8 kHz sweep through dcblock+hpf, then the sub-cutoff
    # band (30-55 Hz, cutoff 70 Hz) is attenuated >= 4 dB and the mid band
    # (500-4000 Hz) passes within +-0.6 dB.
    x = _chirp(20.0, 8000.0, 2.0)
    out = process_chunk(x, _filter_only())
    assert out.size == x.size
    assert _band_db(out, x, 30.0, 55.0) <= -4.0
    assert abs(_band_db(out, x, 500.0, 4000.0)) <= 0.6


def test_dc_block_reduces_constant_offset_below_1e4() -> None:
    # Given a constant 0.5 offset for 1 s through the dc blocker, then the
    # settled tail (last 200 ms) carries < 1e-4 of residual DC.
    x = np.full(_FS, 0.5, dtype=np.float32)
    out = process_chunk(x, _filter_only())
    assert float(np.max(np.abs(out[-int(0.2 * _FS) :]))) < 1e-4


# --- Zero-input: no-op, no NaN ---------------------------------------------------


def test_zero_chunk_passes_untouched_without_nan() -> None:
    # Given an exact-zero chunk with every stage enabled and a fresh state,
    # then the output is exactly zero and finite (silence in -> silence out).
    state = _state()
    out = process_chunk(np.zeros(1234, dtype=np.float32), state)
    assert np.array_equal(out, np.zeros(1234, dtype=np.float32))
    assert bool(np.isfinite(out).all())


def test_zero_chunk_after_audio_stays_finite_without_nan() -> None:
    # Given a pause-silence chunk arriving mid-run (dirty filter state), then
    # the output stays finite, NaN-free and bounded (decaying filter tails).
    state = _state()
    prev = process_chunk(_chirp(100.0, 2000.0, 0.5), state)
    out = process_chunk(np.zeros(480, dtype=np.float32), state)
    assert bool(np.isfinite(out).all())
    # The pause carries only the decaying filter tail: it can never exceed
    # the level of the audio that preceded it.
    assert float(np.max(np.abs(out))) <= float(np.max(np.abs(prev)))


# --- Upmixes ----------------------------------------------------------------------


def test_upmix_dual_returns_n_by_2_dual_mono() -> None:
    x = np.linspace(-0.5, 0.5, 1000, dtype=np.float32)
    out = upmix_dual(x)
    assert out.shape == (1000, 2)
    assert np.array_equal(out[:, 0], x)
    assert np.array_equal(out[:, 1], x)


def test_upmix_haas_shape_delay_and_attenuation() -> None:
    # Given a 1000-sample chunk, then the Haas pair is (N, 2); the left
    # channel is the dry input, the right channel is delayed by
    # round(12 ms * 24) = 288 samples and attenuated by -3 dB, with the
    # first 288 right samples zeroed (sample count preserved).
    x = _sine(0.4, 1000.0, 1000.0 / _FS)
    out = upmix_haas(x)
    assert out.shape == (1000, 2)
    assert np.array_equal(out[:, 0], x)
    right = out[:, 1]
    assert np.array_equal(right[:288], np.zeros(288, dtype=np.float32))
    expected = 10.0 ** (-3.0 / 20.0) * x[: 1000 - 288].astype(np.float64)
    assert np.allclose(right[288:], expected, rtol=1e-6)


# --- Length preservation ----------------------------------------------------------


@pytest.mark.parametrize("size", [1, 2, 333, 4096])
def test_length_preserved_for_every_chunk_size(size: int) -> None:
    rng = np.random.default_rng(7)
    x = (0.1 * rng.standard_normal(size)).astype(np.float32)
    out = process_chunk(x, _state())
    assert out.shape == (size,)
    assert out.dtype == np.float32


# --- Granularity invariance ---------------------------------------------------------


def test_granularity_invariance_small_chunks_vs_whole_array() -> None:
    # Given the same 5000 samples (noise plus a limiter-engaging peak) fed
    # once whole and once as 333-sample chunks within one state each, then
    # both feeds produce identical output within float32 rounding.
    rng = np.random.default_rng(0)
    x = (0.15 * rng.standard_normal(5000)).astype(np.float32)
    x[1000] += np.float32(2.0)  # engage the limiter's attack
    x[3500] -= np.float32(1.5)
    whole = process_chunk(x, _state())
    state = _state()
    pieces = [process_chunk(x[i : i + 333], state) for i in range(0, x.size, 333)]
    chunked = np.concatenate(pieces)
    assert np.allclose(chunked, whole, rtol=1e-5, atol=1e-7)


def test_state_reset_clears_filter_memory() -> None:
    # Given a reset() between runs, then a zero chunk afterwards is exactly
    # zero again (filter memory and gains did not leak across the boundary).
    state = _state()
    process_chunk(_chirp(50.0, 4000.0, 0.5), state)
    state.reset()
    out = process_chunk(np.zeros(480, dtype=np.float32), state)
    assert np.array_equal(out, np.zeros(480, dtype=np.float32))


# --- Leveling sanity (boost quiet, rein loud) ---------------------------------------


def test_leveling_boosts_quiet_signal() -> None:
    # Given a quiet 2 s tone (RMS ~0.021) through leveling only, then the
    # slew-limited gain has risen enough to more than double the level.
    x = _sine(0.03, 1000.0, 2.0)
    out = process_chunk(x, _state(dcblock=False, hpf=False, clip=False, limit=False))
    assert _rms(out[-int(0.5 * _FS) :]) > 2.0 * _rms(x)


def test_leveling_reins_loud_signal() -> None:
    # Given a loud 2 s tone (RMS ~0.354) through leveling only, then the
    # gain has eased down to keep the output below ~0.75x of the input.
    x = _sine(0.5, 1000.0, 2.0)
    out = process_chunk(x, _state(dcblock=False, hpf=False, clip=False, limit=False))
    assert _rms(out[-int(0.5 * _FS) :]) < 0.75 * _rms(x)


# --- Failure paths -------------------------------------------------------------------


def test_empty_chunk_raises_value_error() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        process_chunk(np.zeros(0, dtype=np.float32), _state())


def test_2d_chunk_raises_value_error() -> None:
    with pytest.raises(ValueError, match="1-D"):
        process_chunk(np.zeros((100, 2), dtype=np.float32), _state())


def test_hpf_cutoff_range_enforced() -> None:
    with pytest.raises(ValueError, match="60-80"):
        PostprocConfig(hpf_cutoff_hz=59.9)
    with pytest.raises(ValueError, match="60-80"):
        PostprocConfig(hpf_cutoff_hz=80.1)
    assert PostprocConfig(hpf_cutoff_hz=60.0).hpf_cutoff_hz == 60.0
    assert PostprocConfig(hpf_cutoff_hz=80.0).hpf_cutoff_hz == 80.0


# --- Plugin seam ----------------------------------------------------------------------


def test_offline_stage_registry_contract() -> None:
    # The loudness baseline is registered (todo 4); its optional package is
    # declared in the dep map the CLI probes at dispatch.
    assert isinstance(OFFLINE_STAGES, dict)
    assert "loudness" in OFFLINE_STAGES
    assert OFFLINE_STAGE_DEPS["loudness"] == "pyloudnorm"
    assert set(OFFLINE_STAGE_DEPS) <= set(OFFLINE_STAGES)


# --- One-pole helper: matches the scalar recurrence -----------------------------------


def test_one_pole_matches_scalar_recurrence() -> None:
    rng = np.random.default_rng(3)
    u = rng.standard_normal(2000)
    coef = 0.999
    out = _one_pole(u, 0.0, coef)
    y = 0.0
    for n, un in enumerate(u.tolist()):
        y = coef * y + (1.0 - coef) * un
        assert math.isclose(float(out[n]), y, rel_tol=1e-9, abs_tol=1e-12)
