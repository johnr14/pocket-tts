"""Tests for ``preprocessing.voice_clip`` (silence-aware 30 s ref clip, todo 3).

Covers the plan's acceptance list: constant pinning, WAV-header probe,
short/boundary identity passthrough (object identity via ``is``), the
silence cut at the region end, the region-start fallback when the region
straddles the cap, the hard-cut fallback at exactly ``int(30*sr)`` samples,
the temp-WAV shape, and the soundfile-missing / helper-failure
warn-and-skip paths. Fully offline: fixtures + synthetic numpy signals, no
model, no network.

## MOCKS
``voice_clip._warn_skip`` is monkeypatched with a recording stub in the
failure-path tests (the real logger lands in todo 5);
``sys.modules["soundfile"] = None`` exercises the no-soundfile environment
regardless of what is installed.
"""

from __future__ import annotations

import logging
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from preprocessing.voice_clip import (
    FRAME_MS,
    MAX_REF_SECONDS,
    MIN_SILENCE_MS,
    SEARCH_WINDOW_S,
    SILENCE_THRESHOLD_DB,
    ClipInfo,
    _read,
    _Undecodable,
    _warn_skip,
    find_cut,
    maybe_clip_source,
    probe,
    warn_clipped,
    write_clipped,
)

_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "voice_clip"
_SR = 24000


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Decode a 16-bit WAV the same way upstream ``audio_read`` does."""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    return x / 32768.0, sr


def _write_wav(path: Path, samples: np.ndarray, sr: int = _SR) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.astype(np.int16).tobytes())
    return path


def _tone(seconds: float, sr: int = _SR, amp: float = 0.3) -> np.ndarray:
    """A loud enough (well above SILENCE_THRESHOLD_DB) integer-period sine."""
    n = int(seconds * sr)
    t = np.arange(n) / sr
    return (amp * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)


# --- constants ------------------------------------------------------------------


def test_constants_pinned() -> None:
    assert MAX_REF_SECONDS == 30
    assert SILENCE_THRESHOLD_DB == -40
    assert FRAME_MS == 20
    assert MIN_SILENCE_MS == 150
    assert SEARCH_WINDOW_S == (25.0, 30.0)


# --- probe ----------------------------------------------------------------------


def test_probe_reads_wav_header() -> None:
    assert probe(_FIXTURES / "long_silence.wav") == (744000, 24000)
    assert probe(_FIXTURES / "boundary_30s.wav") == (720000, 24000)
    assert probe(_FIXTURES / "short_10s.wav") == (240000, 24000)


def test_probe_wav_header_works_without_soundfile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "soundfile", None)
    assert probe(_FIXTURES / "short_10s.wav") == (240000, 24000)


def test_probe_raises_undecodable_without_soundfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "soundfile", None)
    mp3 = tmp_path / "voice.mp3"
    mp3.write_bytes(b"\x00\x01")  # bytes never parsed: soundfile fails first
    with pytest.raises(_Undecodable):
        probe(mp3)


# --- find_cut -------------------------------------------------------------------


def test_find_cut_short_and_boundary_return_none() -> None:
    assert find_cut(_tone(10.0), _SR) is None
    boundary, _sr = _read_wav(_FIXTURES / "boundary_30s.wav")
    assert boundary.size == int(MAX_REF_SECONDS * _SR)
    assert find_cut(boundary, _SR) is None


def test_find_cut_silence_region_end_on_fixture() -> None:
    x, sr = _read_wav(_FIXTURES / "long_silence.wav")
    # Digital-silence pocket 27.8-28.2 s: cut lands exactly at its end.
    assert find_cut(x, sr) == int(28.2 * sr)


def test_find_cut_hard_cut_fallback_sample_exact_on_fixture() -> None:
    x, sr = _read_wav(_FIXTURES / "long_no_silence.wav")
    assert find_cut(x, sr) == int(30 * sr)


def test_find_cut_region_start_fallback_when_region_straddles_cap() -> None:
    # sr chosen so a 20 ms frame does not divide the 25-30 s window evenly:
    # the last window frame then ends past the cap, so a trailing silence
    # region straddles it and the cut falls back to the region start.
    sr = 11025
    win_start = int(SEARCH_WINDOW_S[0] * sr)
    fl = FRAME_MS * sr // 1000
    silence_start = win_start + 240 * fl  # on the frame grid, ~29.79 s
    x = _tone(31.0, sr)
    x[silence_start:] = 0.0
    assert x.size > int(MAX_REF_SECONDS * sr)
    assert find_cut(x, sr) == silence_start


# --- write_clipped --------------------------------------------------------------


def test_write_clipped_writes_16bit_mono_at_original_sr(tmp_path: Path) -> None:
    sr = 22050
    x = _tone(1.0, sr)
    out = write_clipped(x, sr, 1000, tmp_path)
    try:
        with wave.open(str(out), "rb") as w:
            assert w.getnchannels() == 1
            assert w.getsampwidth() == 2
            assert w.getframerate() == sr
            assert w.getnframes() == 1000
    finally:
        out.unlink()


# --- maybe_clip_source ----------------------------------------------------------


def test_maybe_clip_source_short_passthrough_is_identity() -> None:
    p = _FIXTURES / "short_10s.wav"
    out, info = maybe_clip_source(p)
    assert out is p  # the ORIGINAL object, not a copy or re-wrapped Path
    assert info is None


def test_maybe_clip_source_boundary_exact_passthrough_is_identity() -> None:
    p = _FIXTURES / "boundary_30s.wav"
    out, info = maybe_clip_source(p)
    assert out is p
    assert info is None


def test_maybe_clip_source_safetensors_and_predefined_untouched() -> None:
    sidecar = Path("/voices/alba/speaker_en.safetensors")
    out, info = maybe_clip_source(sidecar)
    assert out is sidecar
    assert info is None
    predefined = "alba"
    out, info = maybe_clip_source(predefined)
    assert out is predefined
    assert info is None


def test_maybe_clip_source_clips_long_at_silence_region_end() -> None:
    p = _FIXTURES / "long_silence.wav"
    out, info = maybe_clip_source(p)
    assert isinstance(out, Path) and out is not p
    try:
        assert info == ClipInfo(orig_n=744000, clip_n=int(28.2 * _SR), sr=_SR)
        assert probe(out) == (int(28.2 * _SR), _SR)
    finally:
        out.unlink()


def test_maybe_clip_source_hard_cut_fallback() -> None:
    p = _FIXTURES / "long_no_silence.wav"
    out, info = maybe_clip_source(p)
    assert isinstance(out, Path) and out is not p
    try:
        assert info == ClipInfo(orig_n=744000, clip_n=int(30 * _SR), sr=_SR)
        assert probe(out) == (int(30 * _SR), _SR)
    finally:
        out.unlink()


def test_maybe_clip_source_undecodable_warns_and_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "soundfile", None)
    mp3 = tmp_path / "voice.mp3"
    mp3.write_bytes(b"\x00\x01")
    seen: list[tuple[object, Exception]] = []
    monkeypatch.setattr(
        "preprocessing.voice_clip._warn_skip", lambda src, exc: seen.append((src, exc))
    )
    out, info = maybe_clip_source(mp3)
    assert out is mp3  # identity passthrough on the failure path too
    assert info is None
    assert len(seen) == 1
    assert seen[0][0] is mp3
    assert isinstance(seen[0][1], _Undecodable)


def test_maybe_clip_source_any_helper_exception_warns_and_skips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(path: object) -> tuple[int, int]:
        raise RuntimeError("simulated probe failure")

    monkeypatch.setattr("preprocessing.voice_clip.probe", boom)
    seen: list[tuple[object, Exception]] = []
    monkeypatch.setattr(
        "preprocessing.voice_clip._warn_skip", lambda src, exc: seen.append((src, exc))
    )
    p = _FIXTURES / "long_silence.wav"
    out, info = maybe_clip_source(p)
    assert out is p
    assert info is None
    assert len(seen) == 1 and isinstance(seen[0][1], RuntimeError)


def test_read_matches_probe_shape_on_fixture() -> None:
    x, sr = _read(_FIXTURES / "short_10s.wav")
    assert sr == _SR
    assert x.dtype == np.float32
    assert x.shape == (240000,)
    assert float(np.max(np.abs(x))) <= 1.0


# --- warn_clipped (todo 5) -------------------------------------------------------


_VC_LOGGER = "preprocessing.voice_clip"


def test_warn_clipped_emits_pinned_payload(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("preprocessing.voice_clip._warned_sources", set())
    with caplog.at_level(logging.WARNING, logger=_VC_LOGGER):
        warn_clipped("hf://kyutai/tts-voices/long.wav", 744000, 676800, 24000)
    records = [r for r in caplog.records if r.name == _VC_LOGGER]
    assert len(records) == 1
    rec = records[0]
    assert rec.levelno == logging.WARNING
    # Pinned payload: source repr, both sample counts, both durations.
    assert rec.getMessage() == (
        "voice ref 'hf://kyutai/tts-voices/long.wav' is 744000 samples (31.0s); "
        "clipped to 676800 samples (28.2s) at nearest silence"
    )


def test_warn_clipped_second_call_same_key_is_silent(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("preprocessing.voice_clip._warned_sources", set())
    src = "hf://kyutai/tts-voices/long.wav"
    with caplog.at_level(logging.WARNING, logger=_VC_LOGGER):
        warn_clipped(src, 744000, 676800, 24000)
        warn_clipped(src, 744000, 676800, 24000)
    assert len([r for r in caplog.records if r.name == _VC_LOGGER]) == 1


def test_warn_clipped_once_survives_many_other_keys(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LRU-eviction-style reload: 20 other voices warned in between must not
    re-arm the original key (the registry is a plain set, not an LRU)."""
    monkeypatch.setattr("preprocessing.voice_clip._warned_sources", set())
    src = "hf://kyutai/tts-voices/long.wav"
    with caplog.at_level(logging.WARNING, logger=_VC_LOGGER):
        warn_clipped(src, 744000, 676800, 24000)
        for i in range(20):
            warn_clipped(f"hf://kyutai/tts-voices/other_{i}.wav", 744000, 720000, 24000)
        warn_clipped(src, 744000, 676800, 24000)
    orig = [r for r in caplog.records if r.name == _VC_LOGGER and "long.wav" in r.getMessage()]
    assert len(orig) == 1


def test_warn_skip_logs_plain_warning(caplog: pytest.LogCaptureFixture) -> None:
    """The failure hook warns (plainly, not warn-once) for undecodable probes."""
    exc = RuntimeError("probe exploded")
    with caplog.at_level(logging.WARNING, logger=_VC_LOGGER):
        _warn_skip(Path("/voices/long.mp3"), exc)
    records = [r for r in caplog.records if r.name == _VC_LOGGER]
    assert len(records) == 1
    assert records[0].levelno == logging.WARNING
    assert "/voices/long.mp3" in records[0].getMessage()
    assert "probe exploded" in records[0].getMessage()


# --- todo 6: dispatch bypass + undecodable warn-and-skip (helper level) ----------


def test_maybe_clip_source_safetensors_path_bypasses_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``.safetensors`` Path returns the identical object WITHOUT probing."""
    calls: list[object] = []

    def record_probe(path: object) -> tuple[int, int]:
        calls.append(path)
        return (0, _SR)

    monkeypatch.setattr("preprocessing.voice_clip.probe", record_probe)
    sidecar = Path("/voices/alba/speaker_en.safetensors")
    out, info = maybe_clip_source(sidecar)
    assert out is sidecar  # the ORIGINAL object, identity-preserved
    assert info is None
    assert calls == []  # dispatch bypass: never probed


def test_maybe_clip_source_predefined_name_bypasses_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """A predefined voice-name str returns the identical object WITHOUT probing."""
    calls: list[object] = []

    def record_probe(path: object) -> tuple[int, int]:
        calls.append(path)
        return (0, _SR)

    monkeypatch.setattr("preprocessing.voice_clip.probe", record_probe)
    predefined = "alba"
    out, info = maybe_clip_source(predefined)
    assert out is predefined  # the ORIGINAL str, identity-preserved
    assert info is None
    assert calls == []  # dispatch bypass: never probed


def test_maybe_clip_source_url_str_never_downloads_at_helper_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A URL str passes through without the helper ever downloading.

    At helper level a URL str is probed as a (nonexistent) local path, so it
    degrades through warn-and-skip; the actual download belongs to todo 4's
    ``_load`` hook, which is why ``download_if_necessary`` must stay untouched
    here — the raising stub proves the helper never calls it.
    """

    def no_download(file_path: object) -> Path:
        raise AssertionError("helper must not download; the _load hook does")

    monkeypatch.setattr("pocket_tts.utils.utils.download_if_necessary", no_download)
    seen: list[tuple[object, Exception]] = []
    monkeypatch.setattr(
        "preprocessing.voice_clip._warn_skip", lambda src, exc: seen.append((src, exc))
    )
    url = "hf://kyutai/tts-voices/alba-mackenna/casual.wav"
    out, info = maybe_clip_source(url)
    assert out is url  # pass-through, no raise
    assert info is None
    assert len(seen) == 1  # degraded via the documented warn-and-skip path
    assert isinstance(seen[0][1], FileNotFoundError)  # probe hit a nonexistent path


def test_maybe_clip_source_mp3_without_soundfile_warns_and_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ``.mp3`` Path with soundfile blocked warns and passes the ORIGINAL through."""
    monkeypatch.setitem(sys.modules, "soundfile", None)
    mp3 = tmp_path / "long_ref.mp3"
    mp3.write_bytes(b"ID3" + b"\x00" * 16)  # bytes never parsed: soundfile fails first
    seen: list[tuple[object, Exception]] = []
    monkeypatch.setattr(
        "preprocessing.voice_clip._warn_skip", lambda src, exc: seen.append((src, exc))
    )
    out, info = maybe_clip_source(mp3)
    assert out is mp3  # identity passthrough on the failure path
    assert info is None
    assert len(seen) == 1
    assert seen[0][0] is mp3
    assert isinstance(seen[0][1], _Undecodable)


# --- todo 9 (F3): path-shaped `--voice` strs are clipped, bare names untouched ----


def test_maybe_clip_source_clips_long_path_str(tmp_path: Path) -> None:
    """``--voice /path/x.wav`` arrives as a raw str (F3) and must clip like a Path."""
    local = tmp_path / "long_silence.wav"
    local.write_bytes((_FIXTURES / "long_silence.wav").read_bytes())
    out, info = maybe_clip_source(str(local))
    assert isinstance(out, Path) and out != local
    try:
        assert info == ClipInfo(orig_n=744000, clip_n=int(28.2 * _SR), sr=_SR)
        assert probe(out) == (int(28.2 * _SR), _SR)
    finally:
        out.unlink()


def test_maybe_clip_source_short_path_str_is_identity() -> None:
    """A <=30 s path-shaped str returns the ORIGINAL str object (`is`), not a Path."""
    src = str(_FIXTURES / "short_10s.wav")
    out, info = maybe_clip_source(src)
    assert out is src  # byte-preserved upstream flow: upstream re-Paths it anyway
    assert info is None


def test_maybe_clip_source_undecodable_path_str_warns_and_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path-shaped str that cannot be probed (nonexistent target + no soundfile)
    warns and passes the ORIGINAL str through (warn-and-skip degradation)."""
    monkeypatch.setitem(sys.modules, "soundfile", None)
    src = str(tmp_path / "missing.mp3")
    seen: list[tuple[object, Exception]] = []
    monkeypatch.setattr(
        "preprocessing.voice_clip._warn_skip", lambda src, exc: seen.append((src, exc))
    )
    out, info = maybe_clip_source(src)
    assert out is src  # identity passthrough on the failure path
    assert info is None
    assert len(seen) == 1
    assert seen[0][0] is src
    assert isinstance(seen[0][1], _Undecodable)
