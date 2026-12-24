"""T2 — the stereo sinks: ``stereo_wav.StereoWAVWriter`` and the interleaved
``--pcm-out`` write path (``cli._write_pcm_stereo``).

The writer is an exact mirror of the vendored mono ``StreamingWAVWriter``
(channels being the only change), so every parity test drives the REAL
vendored mono class — never a copy — and compares frame counts and bytes.
Fully offline: numpy chunks in, tmp_path files / fake stdouts out, no model.
"""

from __future__ import annotations

import sys
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

# The repo is a virtual (unpacked) uv project until the build-system lands, so
# add the project root to sys.path before importing the package under test
# (same guard as test_cli.py; harmless once conftest has run).
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from pocket_tts.data.audio import StreamingWAVWriter

from pocket_tts_stream import stereo_wav
from pocket_tts_stream.model_cache import ModelLoadError
from pocket_tts_stream.stereo_wav import StereoWAVWriter, stereo_pcm_bytes

_RATE = 24000
_TAIL_FRAMES = int(_RATE * 0.2)  # the 200 ms finalize tail, same sample count as mono


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _PcmSink:
    """Fake binary stdout: records written bytes; can break the pipe per write."""

    def __init__(self, break_on_write: bool = False) -> None:
        self._buf = bytearray()
        self._break = break_on_write
        self.fd = 99  # a dummy fd, never a real one

    def write(self, data: bytes) -> int:
        if self._break:
            raise BrokenPipeError
        self._buf.extend(data)
        return len(data)

    def flush(self) -> None:
        pass

    def fileno(self) -> int:
        return self.fd

    def getvalue(self) -> bytes:
        return bytes(self._buf)


class _FakeStdout:
    """Stand-in for ``sys.stdout``; the stereo sink only writes to ``.buffer``."""

    def __init__(self, buffer: _PcmSink) -> None:
        self.buffer = buffer


class _UnseekableSink:
    """A write-only stream: no seek/tell/seekable -> the unseekable WAV path."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def write(self, data: bytes) -> int:
        self._buf.extend(data)
        return len(data)

    def flush(self) -> None:
        pass

    def getvalue(self) -> bytes:
        return bytes(self._buf)


def _raising_chunks(exc: BaseException) -> Iterator[np.ndarray]:
    """A stereo chunk iterator that yields once, then fails like a real stream."""
    yield np.zeros((1, 2), dtype=np.float32)
    raise exc


# ---------------------------------------------------------------------------
# StereoWAVWriter — the mirror
# ---------------------------------------------------------------------------


# [a] the header is 2 channels at the sink rate, 16-bit.
def test_a_stereo_wav_header_is_two_channels_at_sink_rate(tmp_path: Path) -> None:
    path = tmp_path / "out.wav"
    with open(path, "wb") as out:
        writer = StereoWAVWriter(out, _RATE)
        writer.write_header(_RATE)
        writer.write_pcm_data(np.zeros((100, 2), dtype=np.float32))
        writer.finalize()

    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 2
        assert w.getframerate() == _RATE
        assert w.getsampwidth() == 2


# [b] the 200 ms finalize tail has the same sample count as the vendored mono
# writer, and the interleaved data is the exact dual-mono expansion of it.
def test_b_finalize_tail_matches_the_vendored_mono_writer(tmp_path: Path) -> None:
    mono_path = tmp_path / "mono.wav"
    stereo_path = tmp_path / "stereo.wav"
    chunk = np.linspace(-0.9, 0.9, 1234, dtype=np.float32)

    with open(mono_path, "wb") as out:
        mono = StreamingWAVWriter(out, _RATE)
        mono.write_header(_RATE)
        mono.write_pcm_data(torch.from_numpy(chunk))
        mono.finalize()

    with open(stereo_path, "wb") as out:
        stereo = StereoWAVWriter(out, _RATE)
        stereo.write_header(_RATE)
        stereo.write_pcm_data(np.stack((chunk, chunk), axis=1))
        stereo.finalize()

    with wave.open(str(mono_path), "rb") as mono_w, wave.open(str(stereo_path), "rb") as w:
        assert w.getnchannels() == 2
        assert w.getframerate() == mono_w.getframerate()
        assert w.getnframes() == mono_w.getnframes()  # same tail sample-count logic
        assert mono_w.getnframes() == 1234 + _TAIL_FRAMES
        mono_samples = np.frombuffer(mono_w.readframes(-1), dtype=np.int16)
        frames = np.frombuffer(w.readframes(-1), dtype=np.int16).reshape(-1, 2)
        assert (frames[:, 0] == mono_samples).all()
        assert (frames[:, 1] == mono_samples).all()


# [c] first-chunk buffering: a tiny first chunk is held (not even the header is
# written yet), then everything — buffered, crossing, and later chunks — lands
# once the target length is crossed. FIRST_CHUNK_LENGTH_SECONDS is patched on
# the mirror module (the same name the vendored module reads, default 0).
def test_c_first_chunk_buffering_holds_tiny_chunks_until_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stereo_wav, "FIRST_CHUNK_LENGTH_SECONDS", 0.05)  # 1200 samples
    path = tmp_path / "out.wav"
    first = np.zeros((100, 2), dtype=np.float32)  # 400 B < the 4800 B target: held
    crossing = np.zeros((2000, 2), dtype=np.float32)  # total 8400 B: flush
    direct = np.zeros((500, 2), dtype=np.float32)  # buffer released: straight write

    with open(path, "wb") as out:
        writer = StereoWAVWriter(out, _RATE)
        writer.write_header(_RATE)
        writer.write_pcm_data(first)
        assert path.stat().st_size == 0  # buffering deferred every byte, header included
        writer.write_pcm_data(crossing)
        writer.write_pcm_data(direct)
        writer.finalize()

    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 2
        assert w.getnframes() == 100 + 2000 + 500 + _TAIL_FRAMES


# [d] finalize-after-interrupt: an interrupted stream (chunks written, then a
# KeyboardInterrupt, never a clean end) still finalizes to a valid WAV through
# the same finally-block pattern _write_wav uses. The sharpest variant: the
# interrupt hits while the buffer still holds unflushed bytes.
def test_d_finalize_after_interrupted_stream_leaves_a_valid_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stereo_wav, "FIRST_CHUNK_LENGTH_SECONDS", 0.05)
    path = tmp_path / "out.wav"
    with open(path, "wb") as out:
        writer = StereoWAVWriter(out, _RATE)
        writer.write_header(_RATE)
        try:
            for _ in range(3):
                writer.write_pcm_data(np.zeros((100, 2), dtype=np.float32))
            raise KeyboardInterrupt
        except KeyboardInterrupt:
            pass
        writer.finalize()

    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 2
        assert w.getnframes() == 3 * 100 + _TAIL_FRAMES


# [e] unseekable stream (stdout piping): the writer sets the huge streaming
# frame count instead of relying on seeks, and finalize() still closes cleanly
# because _patchheader is neutralized — the data size in the header must stay
# the streaming value, never patched back to the actual byte count.
def test_e_unseekable_stream_finalizes_with_the_streaming_header() -> None:
    sink = _UnseekableSink()
    writer = StereoWAVWriter(sink, _RATE)
    writer.write_header(_RATE)
    writer.write_pcm_data(np.array([[1.0, 0.0]], dtype=np.float32))
    writer.write_pcm_data(np.zeros((10, 2), dtype=np.float32))
    writer.finalize()

    data = sink.getvalue()
    assert len(data) > 44  # header + data + tail all reached the fake stdout
    channels = int(np.frombuffer(data, dtype="<u2", offset=22, count=1)[0])
    rate = int(np.frombuffer(data, dtype="<u4", offset=24, count=1)[0])
    data_size = int(np.frombuffer(data, dtype="<u4", offset=40, count=1)[0])
    assert (channels, rate, data_size) == (2, _RATE, 1_000_000_000 * 4)


# ---------------------------------------------------------------------------
# cli._write_pcm_stereo — the interleaved --pcm-out write half
# ---------------------------------------------------------------------------


# [f] L/R layout: 1.0/0.0 pairs come out as int16 L-first interleaved bytes,
# 4 bytes per mono sample, same clip/scale semantics as the mono sink.
def test_f_stereo_pcm_out_interleaves_left_right(monkeypatch: pytest.MonkeyPatch) -> None:
    from pocket_tts_stream.cli import _write_pcm_stereo

    pairs = np.array([[1.0, 0.0], [0.5, -0.5], [0.0, 1.0]], dtype=np.float32)
    sink = _PcmSink()
    monkeypatch.setattr(sys, "stdout", _FakeStdout(sink))

    _write_pcm_stereo(iter([pairs]))

    data = sink.getvalue()
    assert len(data) == 4 * 3
    frames = np.frombuffer(data, dtype=np.int16).reshape(-1, 2)
    assert [tuple(frame) for frame in frames] == [(32767, 0), (16383, -16383), (0, 32767)]


# [g] byte count == 4 x the mono sample count, for an odd count (a frame
# misalignment could never hide in an even one); dual-mono stays L == R.
def test_g_stereo_pcm_out_byte_count_is_four_times_the_mono_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pocket_tts_stream.cli import _write_pcm_stereo

    mono = np.linspace(-1.0, 1.0, 97, dtype=np.float32)
    sink = _PcmSink()
    monkeypatch.setattr(sys, "stdout", _FakeStdout(sink))

    _write_pcm_stereo(iter([np.stack((mono, mono), axis=1)]))

    data = sink.getvalue()
    assert len(data) == 4 * 97
    frames = np.frombuffer(data, dtype=np.int16).reshape(-1, 2)
    assert (frames[:, 0] == frames[:, 1]).all()


# [h] the converter is the single seam both stereo sinks share: a non-(N, 2)
# chunk is a clean ValueError, never silent garbage on the wire.
def test_h_stereo_pcm_bytes_rejects_non_stereo_shapes() -> None:
    with pytest.raises(ValueError, match=r"\(N, 2\)"):
        stereo_pcm_bytes(np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError, match=r"\(N, 2\)"):
        stereo_pcm_bytes(np.zeros((4, 3), dtype=np.float32))


# [i] a consumer closing the pipe early -> clean exit 0 with the devnull
# redirect, byte-for-byte the mono _write_pcm behavior (G11).
def test_i_stereo_pcm_broken_pipe_exits_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    import typer

    from pocket_tts_stream import cli

    sink = _PcmSink(break_on_write=True)
    monkeypatch.setattr(sys, "stdout", _FakeStdout(sink))
    opened: list[Any] = []
    dup2d: list[Any] = []
    monkeypatch.setattr(os, "open", lambda *a, **k: opened.append((a, k)) or 42)
    monkeypatch.setattr(os, "dup2", lambda a, b: dup2d.append((a, b)) or None)

    with pytest.raises(typer.Exit) as excinfo:
        cli._write_pcm_stereo(iter([np.zeros((10, 2), dtype=np.float32)]))

    assert excinfo.value.exit_code == 0
    assert opened, "devnull must be opened to silence the interpreter's final flush"
    assert dup2d == [(42, 99)], "stdout's fd must be redirected to the devnull fd"


# [j] a mid-stream abort / interrupt surfaces as exit 1 with the same stderr
# message the mono sink prints — the write half never changes the contract.
@pytest.mark.parametrize(
    "exc",
    [ModelLoadError("boom"), KeyboardInterrupt()],
    ids=["model-load-error", "keyboard-interrupt"],
)
def test_j_stereo_pcm_abort_and_interrupt_exit_one(
    monkeypatch: pytest.MonkeyPatch, exc: BaseException
) -> None:
    import typer

    from pocket_tts_stream import cli

    sink = _PcmSink()
    monkeypatch.setattr(sys, "stdout", _FakeStdout(sink))

    with pytest.raises(typer.Exit) as excinfo:
        cli._write_pcm_stereo(_raising_chunks(exc))

    assert excinfo.value.exit_code == 1
