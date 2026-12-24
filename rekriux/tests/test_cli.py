"""T11 — ``tts_run``: per-run streaming executor.

The four spec tests for sub-cli.md T11 ([a]–[d]), the subtitles-followups T7
tests for the optional ``on_run_done`` per-run callback, plus the T12 (Typer
CLI) and T13 (PCM sink) tests appended below — the fakes are deliberately
plain objects so those later tests reuse them.

Fully offline: a fake model object records every ``generate_audio_stream``
call and yields a minimal tensor-like; ``ModelCache`` gets the fake-loader
pattern from T3/T7. No network, no model download, no pocket-tts import.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

# The repo is a virtual (unpacked) uv project until T12 adds a build-system, so
# the project root is not on sys.path when the bare `pytest` script runs. Add
# it before importing the package under test. (T12's install / T17's conftest
# will supersede this; the guard makes it harmless either way.)
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from typer.testing import CliRunner

from pocket_tts_stream.model_cache import ModelCache
from pocket_tts_stream.state import Run
from pocket_tts_stream.tts_run import tts_run

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _TensorLike:
    """Mimics the torch.Tensor surface pocket-tts' stream yields (detach/cpu/numpy)."""

    def __init__(self, values: list[float]) -> None:
        self._values = values

    def detach(self) -> _TensorLike:
        return self

    def cpu(self) -> _TensorLike:
        return self

    def numpy(self) -> np.ndarray:
        return np.array(self._values, dtype=np.float32)


class FakeModel:
    """Stand-in for a loaded TTS model; records every stream call it receives."""

    def __init__(self, language: str, chunk: list[float]) -> None:
        self.language = language
        self._chunk = chunk
        self.calls: list[dict[str, object]] = []

    def generate_audio_stream(self, **kwargs: object) -> Iterator[_TensorLike]:
        self.calls.append(dict(kwargs))
        yield _TensorLike(self._chunk)


class _MultiChunkModel(FakeModel):
    """A ``FakeModel`` that yields several fixed-size chunks per stream call."""

    def __init__(self, language: str, chunks: list[list[float]]) -> None:
        super().__init__(language, [])
        self._chunks = chunks

    def generate_audio_stream(self, **kwargs: object) -> Iterator[_TensorLike]:
        self.calls.append(dict(kwargs))
        for values in self._chunks:
            yield _TensorLike(values)


def _make_cache(models: dict[str, FakeModel]) -> tuple[ModelCache, list[str]]:
    """A ``ModelCache`` whose fake loader returns the pre-made model per language."""
    loads: list[str] = []

    def loader(**kwargs: object) -> FakeModel:
        language = str(kwargs["language"])
        loads.append(language)
        return models[language]

    return ModelCache(loader=loader, now=lambda: 0.0), loads


def _load(cache: ModelCache, *codes: str) -> None:
    """Simulate the T7/T10 resolution having already loaded these languages."""
    for code in codes:
        cache.get(code)


class _PcmSink:
    """A fake binary-stdout: records written bytes, can break on a byte threshold."""

    def __init__(self, break_after_bytes: int | None = None) -> None:
        self._bytes = bytearray()
        self._break_after = break_after_bytes
        self.fd = 99  # a dummy fd, never a real one

    def write(self, data: bytes) -> int:
        if self._break_after is not None and len(self._bytes) >= self._break_after:
            raise BrokenPipeError
        self._bytes.extend(data)
        return len(data)

    def flush(self) -> None:
        pass

    def fileno(self) -> int:
        return self.fd

    def getvalue(self) -> bytes:
        return bytes(self._bytes)


class _FakeStdout:
    """Stand-in for ``sys.stdout``; the PCM sink only writes to its ``.buffer``."""

    def __init__(self, buffer: _PcmSink) -> None:
        self._buffer = buffer

    @property
    def buffer(self) -> _PcmSink:
        return self._buffer


# ---------------------------------------------------------------------------
# (a) audio run — the stream call carries the run's state and copy_state=True
# ---------------------------------------------------------------------------


def test_audio_run_streams_the_run_state_with_copy_state() -> None:
    model = FakeModel("english", [0.25])
    cache, loads = _make_cache({"english": model})
    _load(cache, "en")  # resolution already loaded EN -> tts_run must be a hit

    state = ("state", "en")
    run = Run("audio", "en", state, "alba", None, "  hello  ", None)

    chunks = list(tts_run([run], cache))

    assert len(model.calls) == 1
    call = model.calls[0]
    assert call["model_state"] is state  # the run's exact state object
    assert call["copy_state"] is True
    # G5 drift resolution: the text passes through UNMODIFIED — build_runs
    # already wrapped it in the double-space pad (no re-padding here).
    assert call["text_to_generate"] == "  hello  "
    # mirrored defaults from pocket_tts.default_parameters (3.0.2)
    assert call["frames_after_eos"] is None
    assert call["max_tokens"] == 50
    assert loads == ["english"]  # exactly one load: the one in _load (a hit)
    assert len(chunks) == 1
    assert chunks[0].dtype == np.float32
    assert np.array_equal(chunks[0], np.array([0.25], dtype=np.float32))


# ---------------------------------------------------------------------------
# (b) pause run — silence of exactly run.ms milliseconds, no stream call
# ---------------------------------------------------------------------------


def test_pause_run_yields_exact_silence_and_never_calls_stream() -> None:
    model = FakeModel("english", [0.25])
    cache, loads = _make_cache({"english": model})
    _load(cache, "en")

    run = Run("pause", "en", None, None, None, "", 500)

    chunks = list(tts_run([run], cache))

    assert len(chunks) == 1  # one chunk per pause run
    silence = chunks[0]
    assert silence.shape == (500 * 24,)  # ms -> samples at 24 kHz
    assert silence.dtype == np.float32
    assert not silence.any()  # all zeros
    assert model.calls == []  # a pause never touches a model
    assert loads == ["english"]  # ... and never triggers a load


# ---------------------------------------------------------------------------
# (c) empty / whitespace-only run — skipped, no stream call (G9)
# ---------------------------------------------------------------------------


def test_empty_or_whitespace_run_is_skipped_without_stream_call() -> None:
    model = FakeModel("english", [0.25])
    cache, _ = _make_cache({"english": model})
    _load(cache, "en")

    state = ("state", "en")
    for text in ("", "   ", "\t\n"):  # one AC, three input shapes
        run = Run("audio", "en", state, "alba", None, text, None)
        assert list(tts_run([run], cache)) == []
        assert model.calls == []  # G9: no stream call, nothing yielded


# ---------------------------------------------------------------------------
# (d) a <lang:fr> run streams through the FR model, never the EN model (R18)
# ---------------------------------------------------------------------------


def test_run_streams_through_its_own_language_model() -> None:
    en = FakeModel("english", [0.1])
    fr = FakeModel("french_24l", [0.2])
    cache, loads = _make_cache({"english": en, "french_24l": fr})
    _load(cache, "en", "fr")  # resolution loaded both -> cache hits below

    # A <lang:fr> run carries the short code exactly as the marker gave it
    # (T7 stores active_language as-given, lowercased).
    runs = [
        Run("audio", "en", ("state", "en"), "alba", None, "  bonjour  ", None),
        Run("audio", "fr", ("state", "fr"), "estelle", None, "  salut  ", None),
    ]

    chunks = list(tts_run(runs, cache))

    # each run's stream call went to its own language's model, never the other
    assert len(en.calls) == 1
    assert len(fr.calls) == 1
    assert en.calls[0]["model_state"] is runs[0].state
    assert fr.calls[0]["model_state"] is runs[1].state
    assert fr.calls[0]["text_to_generate"] == "  salut  "
    # ... and the audio comes back in stream order
    assert len(chunks) == 2
    assert np.array_equal(chunks[0], np.array([0.1], dtype=np.float32))
    assert np.array_equal(chunks[1], np.array([0.2], dtype=np.float32))
    assert loads == ["english", "french_24l"]  # both loads happened in _load


# ---------------------------------------------------------------------------
# T7 (subtitles-followups) — the optional ``on_run_done`` per-run callback.
# One call per run, in stream order, with that run's total sample count.
# The fakes above are reused verbatim so chunk sizes are deterministic.
# ---------------------------------------------------------------------------


# (a) an audio run whose model yields two chunks: the callback receives the
# run index and the run's TOTAL sample count (the sum over all its chunks).
def test_on_run_done_receives_total_sample_count_for_an_audio_run() -> None:
    model = _MultiChunkModel("english", [[1.0] * 24, [1.0] * 10])
    models: dict[str, FakeModel] = {"english": model}
    cache, _ = _make_cache(models)
    _load(cache, "en")
    state = ("state", "en")
    run = Run("audio", "en", state, "alba", None, "  hello  ", None)

    calls: list[tuple[int, int]] = []

    def on_run_done(index: int, samples: int) -> None:
        calls.append((index, samples))

    chunks = list(tts_run([run], cache, on_run_done=on_run_done))

    assert calls == [(0, 34)]  # exactly one call per run, 24 + 10 samples
    assert len(chunks) == 2
    assert [chunk.size for chunk in chunks] == [24, 10]  # where the 34 comes from


# (b) a pause run: the callback receives ms * 24 (the silence chunk's samples).
def test_on_run_done_receives_ms_times_24_for_a_pause_run() -> None:
    model = FakeModel("english", [0.25])
    cache, _ = _make_cache({"english": model})
    _load(cache, "en")
    run = Run("pause", "en", None, None, None, "", 250)

    calls: list[tuple[int, int]] = []

    def on_run_done(index: int, samples: int) -> None:
        calls.append((index, samples))

    chunks = list(tts_run([run], cache, on_run_done=on_run_done))

    assert calls == [(0, 6000)]  # 250 ms * 24 samples/ms
    assert len(chunks) == 1
    assert chunks[0].shape == (6000,)
    assert not chunks[0].any()


# (c) an empty-text run is skipped: the callback still fires, with 0 samples.
def test_on_run_done_receives_zero_for_an_empty_text_run() -> None:
    model = FakeModel("english", [0.25])
    cache, _ = _make_cache({"english": model})
    _load(cache, "en")
    state = ("state", "en")
    run = Run("audio", "en", state, "alba", None, "   ", None)

    calls: list[tuple[int, int]] = []

    def on_run_done(index: int, samples: int) -> None:
        calls.append((index, samples))

    chunks = list(tts_run([run], cache, on_run_done=on_run_done))

    assert calls == [(0, 0)]
    assert chunks == []
    assert model.calls == []  # G9: no stream call, nothing yielded


# (d) a run with no usable state: the callback fires with 0 samples AND the
# pre-existing error path still logs its error.
def test_on_run_done_receives_zero_for_a_no_state_run_and_error_is_still_logged(
    caplog: pytest.LogCaptureFixture
) -> None:
    model = FakeModel("english", [0.25])
    cache, _ = _make_cache({"english": model})
    _load(cache, "en")
    run = Run("audio", "en", None, "alba", None, "  hello  ", None)

    calls: list[tuple[int, int]] = []

    def on_run_done(index: int, samples: int) -> None:
        calls.append((index, samples))

    with caplog.at_level(logging.ERROR):
        chunks = list(tts_run([run], cache, on_run_done=on_run_done))

    assert calls == [(0, 0)]
    assert chunks == []
    assert model.calls == []
    assert "no usable model state" in caplog.text  # the pre-existing error path


# (e) a callback that fails on the FIRST run: the stream survives — every
# chunk of every run is still yielded, in order, and the failure is logged.
def test_on_run_done_raising_on_the_first_run_does_not_kill_the_stream(
    caplog: pytest.LogCaptureFixture
) -> None:
    model = FakeModel("english", [0.1])
    cache, _ = _make_cache({"english": model})
    _load(cache, "en")
    runs = [
        Run("audio", "en", ("state", "en"), "alba", None, "  one  ", None),
        Run("audio", "en", ("state", "en"), "alba", None, "  two  ", None),
    ]

    seen: list[tuple[int, int]] = []

    def on_run_done(index: int, samples: int) -> None:
        if index == 0:
            raise RuntimeError("simulated callback failure")
        seen.append((index, samples))

    with caplog.at_level(logging.ERROR):
        chunks = list(tts_run(runs, cache, on_run_done=on_run_done))

    assert seen == [(1, 1)]  # the second run's callback still fired
    assert len(chunks) == 2  # ... and all chunks of all runs still arrived
    assert np.array_equal(chunks[0], np.array([0.1], dtype=np.float32))
    assert np.array_equal(chunks[1], np.array([0.1], dtype=np.float32))
    assert "on_run_done" in caplog.text


# (e2) a callback that fails on EVERY run (interrupt-robustness probe): every
# run's chunks still arrive, in stream order, and one error is logged per run.
def test_on_run_done_raising_on_every_run_keeps_the_stream_alive(
    caplog: pytest.LogCaptureFixture
) -> None:
    model = FakeModel("english", [0.1])
    cache, _ = _make_cache({"english": model})
    _load(cache, "en")
    runs = [
        Run("audio", "en", ("state", "en"), "alba", None, "  one  ", None),
        Run("audio", "en", ("state", "en"), "alba", None, "  two  ", None),
        Run("pause", "en", None, None, None, "", 25),
    ]

    def on_run_done(index: int, samples: int) -> None:
        raise RuntimeError("always-broken callback")

    with caplog.at_level(logging.ERROR):
        chunks = list(tts_run(runs, cache, on_run_done=on_run_done))

    assert len(chunks) == 3  # all runs' chunks, in stream order
    assert np.array_equal(chunks[0], np.array([0.1], dtype=np.float32))
    assert np.array_equal(chunks[1], np.array([0.1], dtype=np.float32))
    assert chunks[2].shape == (25 * 24,)
    assert not chunks[2].any()
    assert caplog.text.count("on_run_done callback failed") == 3  # one error per run


# (f) BYTE-IDENTITY (regression): with the callback enabled vs left at its
# default (None), a mixed run list yields the same chunks — same count, same
# order, same values — so the callback can never perturb the audio stream.
def test_yields_are_byte_identical_with_on_run_done_enabled_vs_default() -> None:
    model = _MultiChunkModel("english", [[0.5, -0.5], [0.25]])
    models: dict[str, FakeModel] = {"english": model}
    cache, _ = _make_cache(models)
    _load(cache, "en")
    runs = [
        Run("audio", "en", ("state", "en"), "alba", None, "  hello  ", None),
        Run("pause", "en", None, None, None, "", 100),
        Run("audio", "en", ("state", "en"), "alba", None, "", None),  # skipped: empty
    ]

    default = list(tts_run(runs, cache))  # on_run_done left at its default (None)
    enabled = list(tts_run(runs, cache, on_run_done=lambda index, samples: None))

    assert len(enabled) == len(default) == 3
    for got, want in zip(enabled, default):
        assert got.shape == want.shape
        assert np.array_equal(got, want)  # per chunk: same size, dtype, values


# (g) the default ``None`` needs no test of its own: the whole pre-existing
# suite (this file and the others) exercises the default and stays green.


# ---------------------------------------------------------------------------
# T12 — the Typer CLI (``pocket_tts_stream/cli.py``). These invoke the app
# in-process. Importing it pulls in pocket-tts + torch, so the import is done
# lazily (inside ``_invoke`` / the tests that need it) to keep T11's
# fully-offline fakes above independent of a working pocket-tts install.
# ---------------------------------------------------------------------------


def _invoke(*argv: str):
    """Run the ``generate`` command in-process; return the click ``Result``."""
    from pocket_tts_stream.cli import app

    return CliRunner().invoke(app, list(argv))


def _all_output(result) -> str:
    """stdout + stderr regardless of which click attribute they landed in."""
    parts = []
    for attr in ("output", "stdout", "stderr"):
        value = getattr(result, attr, None)
        if isinstance(value, str) and value:
            parts.append(value)
    return "\n".join(parts)


# [a] a missing --voice file is a clear non-zero failure BEFORE any model
# download, and no output file is created (R16/G8).
def test_a_missing_voice_file_fails_before_model_load(tmp_path) -> None:
    missing = tmp_path / "no_such_voice.wav"
    out = tmp_path / "out.wav"
    result = _invoke("hello world", "-o", str(out), "--voice", str(missing))

    assert result.exit_code != 0
    assert "does not exist" in _all_output(result)
    assert not out.exists()  # G8: no sink opened before validation passed


# [b] --dry prints the (language, voice_id, style, text) runs without loading
# or downloading a model (R16).
def test_b_dry_prints_runs_without_loading_a_model(monkeypatch) -> None:
    from pocket_tts import TTSModel

    calls: list[dict] = []

    def _boom(*args: object, **kwargs: object):
        calls.append(dict(kwargs))
        raise AssertionError("a --dry run must never load a real model")

    monkeypatch.setattr(TTSModel, "load_model", _boom)

    result = _invoke("--dry", "hello world")

    assert result.exit_code == 0
    assert calls == []  # the real loader was never reached
    text = _all_output(result)
    assert "run: (" in text
    assert "french_24l" in text  # the default language resolved to a run


# [c] --help shows the kept + new flags; the removed legacy flags are gone (R13).
def test_c_help_shows_new_flags_and_omits_removed_ones(monkeypatch) -> None:
    # Pin the capture width ABOVE the option table's needs: rich ellipsizes
    # long flag labels at the default 80 columns (e.g. --sampler-decode-steps
    # -> --sampler-decode-ste…), which would hide registered flags from the
    # captured text for layout reasons, not registration reasons.
    monkeypatch.setenv("COLUMNS", "200")
    result = _invoke("--help")

    assert result.exit_code == 0
    text = _all_output(result)
    for kept in (
        "--voice",
        "--language",
        "--style",
        "--text-file",
        "--mode",
        "--max-chars",
        "--expand-contractions",
        "--emoji-mode",
        "--no-normalize",
        "--voices-dir",
        "--pcm-out",
        "--model-idle-time",
        "--max-models",
        "--sampler-decode-steps",
        "--temperature",
        "--noise-clamp",
        "--eos-threshold",
        "--frames-after-eos",
        "--max-tokens",
        "--quantize",
        "--seed",
        "--quiet",
        "--print-chunks",
        "--dry",
    ):
        assert kept in text, f"{kept} missing from --help"
    for removed in ("--chunk-size", "--no-copy-state", "--reset-every"):
        assert removed not in text, f"{removed} should be removed"


# [d] --emoji-mode and --no-normalize propagate to build_runs (R20/R21).
def test_d_emoji_mode_and_no_normalize_reach_build_runs(monkeypatch) -> None:
    from pocket_tts_stream import cli

    captured: dict = {}

    def _fake_build_runs(*args: object, **kwargs: object):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(cli, "build_runs", _fake_build_runs)

    result = _invoke("--dry", "--emoji-mode", "strip", "--no-normalize", "hi")

    assert result.exit_code == 0
    assert captured.get("emoji_mode") == "strip"
    assert captured.get("normalize_on") is False


# [e] <|numbers:spell|> parses and logs 'not implemented' (R22).
def test_e_numbers_spell_marker_logs_not_implemented(caplog) -> None:
    import preprocessing.pipeline as _pipeline

    _pipeline._warned_numbers_spell = False  # reset the once-per-process guard

    with caplog.at_level(logging.DEBUG):
        result = _invoke("--dry", "<|numbers:spell|> hello world")

    assert result.exit_code == 0
    assert "not implemented" in caplog.text


# ---------------------------------------------------------------------------
# T12 input source — the positional is literal text only; files go through
# --text-file. The legacy "text or path" probe was a footgun: any string over
# 255 bytes (a single path component) raised ENAMETOOLONG from the existence
# check, and text that happened to match a local filename was silently
# re-read as a file.
# ---------------------------------------------------------------------------


# [f] a long literal text (>255 bytes in a single path component) is treated
# as text, never probed as a path — the ENAMETOOLONG regression.
def test_f_long_literal_text_is_never_probed_as_a_path() -> None:
    long_text = (
        "Un teste de lecture d'un petit article.<|pause:200|> « Un meilleur "
        "accès à la nature est bénéfique pour les individus. Les balades en "
        "forêt et à la campagne, ça fait du bien non seulement au corps mais "
        "aussi à l'esprit »<|pause|>, souligne Hélène Léger, directrice du "
        "Centre de vie de Ripon, hôte du festival."
    )
    assert len(long_text.encode("utf-8")) > 255  # stat() would raise ENAMETOOLONG

    result = _invoke("--dry", long_text)

    assert result.exit_code == 0
    text = _all_output(result)
    assert "could not read input" not in text
    assert "pause: 200ms" in text
    assert "festival" in text  # the sentence was spoken, not read from a file


# [g] a positional that happens to equal an existing local filename is spoken
# as the literal text; the file is never read.
def test_g_positional_matching_an_existing_filename_is_literal_text(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.md").write_text("FILE CONTENT THAT MUST NOT BE SPOKEN", encoding="utf-8")

    result = _invoke("--dry", "notes.md")

    assert result.exit_code == 0
    text = _all_output(result)
    assert "notes.md" in text  # the literal word is the run text
    assert "FILE CONTENT" not in text  # the file was never read


# [h] --text-file still reads the file (the one remaining file-input path).
def test_h_text_file_flag_reads_the_file(tmp_path) -> None:
    source = tmp_path / "input.txt"
    source.write_text("read me from disk, please.", encoding="utf-8")

    result = _invoke("--dry", "--text-file", str(source))

    assert result.exit_code == 0
    assert "read me from disk" in _all_output(result)


# [i] a missing --text-file is a clear non-zero failure, not a traceback.
def test_i_missing_text_file_fails_with_a_clear_error(tmp_path) -> None:
    missing = tmp_path / "no_such_file.txt"

    result = _invoke("--dry", "--text-file", str(missing))

    assert result.exit_code != 0
    assert "could not read input" in _all_output(result)


# ---------------------------------------------------------------------------
# T13 — the PCM sink (``cli._write_pcm``). Written as direct calls (not through
# CliRunner) so the binary stdout and a broken pipe can be exercised without a
# real pipe.
# ---------------------------------------------------------------------------


# [a] --pcm-out writes valid int16 PCM to stdout; byte length is a multiple of 2.
def test_a_pcm_out_writes_valid_int16_pcm_to_stdout(monkeypatch) -> None:
    from pocket_tts_stream.cli import _write_pcm

    model = FakeModel("english", [0.5, -0.5, 1.0, -1.0])
    cache, _ = _make_cache({"english": model})
    _load(cache, "en")
    run = Run("audio", "en", ("state", "en"), "alba", None, "  hello  ", None)

    sink = _PcmSink()
    monkeypatch.setattr(sys, "stdout", _FakeStdout(sink))

    _write_pcm([run], cache, None, 50)

    data = sink.getvalue()
    assert len(data) > 0
    assert len(data) % 2 == 0  # int16 = 2 bytes per sample -> always even
    samples = np.frombuffer(data, dtype=np.int16)
    assert samples.dtype == np.int16
    # 0.5*32767=16383.5->16383, -0.5->-16383, 1.0->32767, -1.0->-32767
    assert list(samples) == [16383, -16383, 32767, -32767]


# [b] a consumer closing the pipe early -> a clean exit (code 0), never a raw
# BrokenPipeError traceback; stdout's fd is redirected to devnull (G11).
def test_b_pcm_broken_pipe_exits_cleanly(monkeypatch) -> None:
    import os

    import typer

    from pocket_tts_stream import cli

    model = FakeModel("english", [0.5])
    cache, _ = _make_cache({"english": model})
    _load(cache, "en")
    run = Run("audio", "en", ("state", "en"), "alba", None, "  hello  ", None)

    sink = _PcmSink(break_after_bytes=0)  # the very first write breaks the pipe
    monkeypatch.setattr(sys, "stdout", _FakeStdout(sink))

    opened: list = []
    dup2d: list = []
    monkeypatch.setattr(os, "open", lambda *a, **k: opened.append((a, k)) or 42)
    monkeypatch.setattr(os, "dup2", lambda a, b: dup2d.append((a, b)) or None)

    with pytest.raises(typer.Exit) as excinfo:
        cli._write_pcm([run], cache, None, 50)

    assert not isinstance(excinfo.value, BrokenPipeError)
    assert excinfo.value.exit_code == 0
    assert opened, "devnull must be opened to silence the interpreter's final flush"
    assert dup2d == [(42, 99)], "stdout's fd must be redirected to the devnull fd"


# ---------------------------------------------------------------------------
# T4 (subtitles-followups) — advisory warn-once for a stale predefined /
# built-in default voice (pocket-tts 3.0.2's commit-pinned embedding,
# @e81d79e). The module flag is process-wide, so every test resets it first
# (the house reset pattern of test_e above; the pre-existing no-`--voice`
# dry tests set it). All invocations are --dry — there is no model in this
# environment — and the call site sits BEFORE the --dry return, so the
# warning is observable without loading anything.
# ---------------------------------------------------------------------------


# (a) no --voice: the model's built-in voice is a predefined one -> exactly
# one WARNING in caplog naming the commit-pinned embedding and the alba
# symptom.
def test_a_no_voice_fires_one_commit_pinned_warning(caplog) -> None:
    from pocket_tts_stream import cli

    cli._warned_stale_default_voice = False  # process-wide flag; reset per test

    with caplog.at_level(logging.DEBUG):
        result = _invoke("--dry", "-l", "english", "hello world")

    assert result.exit_code == 0
    warnings = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING
        and "commit-pinned" in r.getMessage()
        and "alba" in r.getMessage()
    ]
    assert len(warnings) == 1  # exactly one such WARNING


# (b) an explicit predefined name: one WARNING with the name interpolated
# as its repr, 'alba'.
def test_b_predefined_voice_alba_fires_one_named_warning(caplog) -> None:
    from pocket_tts_stream import cli

    cli._warned_stale_default_voice = False

    with caplog.at_level(logging.DEBUG):
        result = _invoke("--dry", "-l", "english", "--voice", "alba", "hello world")

    assert result.exit_code == 0
    warnings = [
        r for r in caplog.records if r.levelno == logging.WARNING and "commit-pinned" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert "'alba'" in warnings[0].getMessage()  # the name, interpolated as a repr


# (c) a local audio file voice computes a fresh embedding: no stale-voice
# warning at all (a path is never in _PREDEFINED_VOICES).
def test_c_local_wav_voice_fires_no_commit_pinned_warning(caplog, tmp_path) -> None:
    import wave

    from pocket_tts_stream import cli

    voice = tmp_path / "my_voice.wav"
    with wave.open(str(voice), "wb") as w:  # a tiny valid int16 mono wav
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x00\x00" * 240)  # 10 ms of silence

    cli._warned_stale_default_voice = False

    with caplog.at_level(logging.DEBUG):
        result = _invoke("--dry", "-l", "english", "--voice", str(voice), "hello world")

    assert result.exit_code == 0
    pinned = [r for r in caplog.records if "commit-pinned" in r.getMessage()]
    assert pinned == []  # a local file voice never warns


# (d) two sequential invocations in one process: the process-wide flag means
# "commit-pinned" appears only once in total.
def test_d_second_generate_in_the_same_process_does_not_repeat_the_warning(caplog) -> None:
    from pocket_tts_stream import cli

    cli._warned_stale_default_voice = False

    with caplog.at_level(logging.DEBUG):
        first = _invoke("--dry", "-l", "english", "hello")
        second = _invoke("--dry", "-l", "english", "world")

    assert first.exit_code == 0
    assert second.exit_code == 0
    pinned = [r for r in caplog.records if "commit-pinned" in r.getMessage()]
    assert len(pinned) == 1  # warn-once per process: the second run is silent


# (e) the warning is advisory only: it fires under --dry (call site before
# the --dry return) but never blocks — the run still exits 0 and prints runs.
def test_e_dry_run_still_fires_the_warning_and_never_blocks(caplog) -> None:
    from pocket_tts_stream import cli

    cli._warned_stale_default_voice = False

    with caplog.at_level(logging.DEBUG):
        result = _invoke("--dry", "-l", "english", "hello world")

    assert result.exit_code == 0  # advisory: never an error, never non-zero
    assert "run: (" in _all_output(result)  # the dry run still prints its runs
    pinned = [r for r in caplog.records if "commit-pinned" in r.getMessage()]
    assert len(pinned) == 1  # it fired under --dry


# ---------------------------------------------------------------------------
# T5 (subtitles-followups) — the ``--no-ellipsis-pause`` opt-out flag.
# Default (flag unset): todo 3's ``build_runs(ellipsis_pause=True)`` maps
# ``...`` / ``…`` to a 250 ms pause run before marker scanning. (a) locks
# that default path (it is already green before the flag exists — it guards
# "must not flip the default"). With the flag, ``generate`` passes
# ``ellipsis_pause=False``: the dots stay literal — (b) is RED until the
# option is added to ``generate``.
# ---------------------------------------------------------------------------


# (a) no flag: "A... B" resolves to audio / pause(250 ms) / audio — the
# default-on ellipsis->pause mapping is visible in the printed runs.
def test_a_default_maps_ellipsis_to_a_pause_run() -> None:
    result = _invoke("--dry", "--print-chunks", "-l", "en", "A... B")

    assert result.exit_code == 0
    # dedupe lines: _all_output joins output+stdout+stderr, and click >= 8.2
    # puts the run lines into both `output` and `stdout` (each line twice)
    lines = {line for line in _all_output(result).splitlines()}
    assert "pause: 250ms" in lines  # the injected pause run, default 250 ms
    assert sum(1 for line in lines if line.startswith("run: (")) == 2
    # the dots are consumed by the mapping: no literal '...' in the audio text
    assert not any("A... B" in line for line in lines)


# (b) --no-ellipsis-pause: no pause run at all; the literal "..." survives
# in the printed audio text.
def test_b_no_ellipsis_pause_keeps_the_dots_literal() -> None:
    result = _invoke("--dry", "--print-chunks", "-l", "en", "--no-ellipsis-pause", "A... B")

    assert result.exit_code == 0
    text = _all_output(result)
    assert not any(line.startswith("pause:") for line in text.splitlines())
    assert "A... B" in text  # the dots stay literal in the single audio run


# ---------------------------------------------------------------------------
# T8 (subtitles-followups) - the CLI wiring for ``--subtitles`` /
# ``--subtitle-cues`` (WAV mode only; a pure side channel that never
# touches the audio). End-to-end via CliRunner, reusing this file's
# fake-model / ModelCache loader pattern (T11/T7): the CLI's
# ``_build_real_model_cache`` is swapped for a cache whose loader yields a
# deterministic model, and the conftest ``patches`` fixture fakes
# ``init_states``/``export_model_state`` so the default (None) voice
# resolves to a built-in state without loading anything. The fake yields a
# fixed-size chunk set per stream call, so the subtitle timings at
# 24 kHz (24 samples/ms) are hand-computable:
#
#   _T8_TEXT = "first part <|pause:250|> second part"
#   run 0 (audio) -> stream call 1 -> 24 + 24 = 48 samples = 2 ms
#   run 1 (pause) -> 250 ms * 24 = 6000 samples (no model call)
#   run 2 (audio) -> stream call 2 -> 72 samples           = 3 ms
#   total = 6120 samples = 255 ms
# ---------------------------------------------------------------------------

_T8_TEXT = "first part <|pause:250|> second part"

# Per stream call (the two audio runs, in stream order), in samples.
_T8_PER_CALL: list[list[int]] = [[24, 24], [72]]

# Byte-exact expected caption files (see the section header for the timings).
_T8_VTT = (
    "WEBVTT\n"
    "\n"
    "NOTE pocket-tts-stream subtitles\n"
    "NOTE language: english\n"
    "\n"
    "0\n"
    "00:00:00.000 --> 00:00:00.002\n"
    "first part\n"
    "\n"
    "2\n"
    "00:00:00.252 --> 00:00:00.255\n"
    "second part\n"
    "\n"
)

_T8_VTT_CONTINUOUS = (
    "WEBVTT\n"
    "\n"
    "NOTE pocket-tts-stream subtitles\n"
    "NOTE language: english\n"
    "\n"
    "00:00:00.000 --> 00:00:00.255\n"
    "first part second part\n"
    "\n"
)

_T8_SRT = (
    "1\n"
    "00:00:00,000 --> 00:00:00,002\n"
    "first part\n"
    "\n"
    "2\n"
    "00:00:00,252 --> 00:00:00,255\n"
    "second part\n"
    "\n"
)


class _T8Model(FakeModel):
    """A ``FakeModel`` yielding a different fixed-size chunk set per call.

    (``_MultiChunkModel`` repeats one set every call, but the CLI streams
    each run through its own ``generate_audio_stream`` call, so the T8
    tests need a per-call schedule.) ``flow_lm`` exists only because the
    resolver's built-in path calls ``init_states(model.flow_lm, ...)``; the
    conftest ``patches`` fixture fakes that function.
    """

    def __init__(self, language: str, per_call: list[list[int]]) -> None:
        super().__init__(language, [])
        self.flow_lm = object()
        self._per_call = per_call

    def generate_audio_stream(self, **kwargs: object) -> Iterator[_TensorLike]:
        self.calls.append(dict(kwargs))
        for n in self._per_call[len(self.calls) - 1]:
            yield _TensorLike([0.5] * n)


@pytest.fixture
def t8_model(monkeypatch: pytest.MonkeyPatch, patches: None) -> _T8Model:
    """Wire the deterministic fake model into the CLI's real ModelCache path."""
    from pocket_tts_stream import cli

    model = _T8Model("english", _T8_PER_CALL)
    monkeypatch.setattr(
        cli,
        "_build_real_model_cache",
        lambda *args: ModelCache(loader=lambda **kwargs: model, now=lambda: 0.0),
    )
    return model


# (a) default (--subtitles off): the WAV is written, no caption file next to
# it. This is green before the flag exists - a regression guard for "off
# creates nothing".
def test_a_subtitles_default_off_creates_no_caption_files(tmp_path, t8_model) -> None:
    out = tmp_path / "out.wav"
    result = _invoke("-l", "english", "-o", str(out), "--no-normalize", _T8_TEXT)

    assert result.exit_code == 0
    assert out.exists()
    assert not (tmp_path / "out.srt").exists()
    assert not (tmp_path / "out.vtt").exists()


# (b) --subtitles vtt: one cue per audio run - the cue ids are the run
# indices (0 and 2: run 1 is the pause and produces no cue) - and the file
# is byte-exact (the timings hand-computed from the fake chunk sizes).
def test_b_subtitles_vtt_writes_one_cue_per_audio_run(tmp_path, t8_model) -> None:
    out = tmp_path / "out.wav"
    result = _invoke(
        "-l", "english", "-o", str(out), "--no-normalize", "--subtitles", "vtt", _T8_TEXT
    )

    assert result.exit_code == 0
    text = (tmp_path / "out.vtt").read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0] == "WEBVTT"  # a WebVTT file
    assert any(line.startswith("NOTE") for line in lines)  # NOTE metadata present
    # one cue block per audio run; ids = those runs' indices
    assert [line for line in lines if line.isdigit()] == ["0", "2"]
    assert sum(1 for line in lines if "-->" in line) == 2
    assert text == _T8_VTT  # byte-exact: 2 ms cue, 250 ms pause, 3 ms cue


# (c) --subtitles srt: sequential 1..n ids and comma-separated timestamps
# (the srt form, vs the vtt '.' separator); no WEBVTT header.
def test_c_subtitles_srt_writes_sequential_ids_with_comma_timestamps(
    tmp_path, t8_model
) -> None:
    out = tmp_path / "out.wav"
    result = _invoke(
        "-l", "english", "-o", str(out), "--no-normalize", "--subtitles", "srt", _T8_TEXT
    )

    assert result.exit_code == 0
    text = (tmp_path / "out.srt").read_text(encoding="utf-8")
    lines = text.splitlines()
    assert not lines[0].startswith("WEBVTT")
    # ids are sequential 1..n (not the run indices)
    assert [line for line in lines if line.isdigit()] == ["1", "2"]
    # every timing line uses the comma millisecond separator
    assert sum(1 for line in lines if "-->" in line and "," in line) == 2
    assert text == _T8_SRT


# (d) --subtitles both: both files next to the WAV.
def test_d_subtitles_both_writes_both_files(tmp_path, t8_model) -> None:
    out = tmp_path / "out.wav"
    result = _invoke(
        "-l", "english", "-o", str(out), "--no-normalize", "--subtitles", "both", _T8_TEXT
    )

    assert result.exit_code == 0
    assert (tmp_path / "out.srt").exists()
    assert (tmp_path / "out.vtt").exists()


# (e) --subtitle-cues continuous: exactly one cue spanning all the audio;
# its end is the total sample count / 24000 = 6120 / 24000 = 0.255 s.
def test_e_subtitles_continuous_is_one_cue_spanning_all_audio(tmp_path, t8_model) -> None:
    out = tmp_path / "out.wav"
    result = _invoke(
        "-l", "english",
        "-o", str(out),
        "--no-normalize",
        "--subtitles", "vtt",
        "--subtitle-cues", "continuous",
        _T8_TEXT,
    )

    assert result.exit_code == 0
    text = (tmp_path / "out.vtt").read_text(encoding="utf-8")
    lines = text.splitlines()
    # exactly one cue block (the header's NOTE lines are not cues)
    timing_lines = [line for line in lines if "-->" in line]
    assert len(timing_lines) == 1
    assert timing_lines[0] == "00:00:00.000 --> 00:00:00.255"
    assert "first part second part" in text  # the two audio runs, joined
    assert text == _T8_VTT_CONTINUOUS


# (f) --pcm-out: subtitles are ignored with a warning; no caption file.
def test_f_subtitles_ignored_with_pcm_out(tmp_path, t8_model, caplog) -> None:
    out = tmp_path / "out.wav"
    with caplog.at_level(logging.INFO):
        result = _invoke(
            "-l", "english",
            "-o", str(out),
            "--no-normalize",
            "--subtitles", "vtt",
            "--pcm-out",
            _T8_TEXT,
        )

    assert result.exit_code == 0
    assert "subtitles ignored with --pcm-out" in caplog.text
    assert not (tmp_path / "out.vtt").exists()
    assert not (tmp_path / "out.srt").exists()


# (g) --dry: subtitles are skipped with an info log; no caption file, and
# no WAV either (dry opens no sink).
def test_g_subtitles_skipped_in_dry_mode(tmp_path, t8_model, caplog) -> None:
    out = tmp_path / "out.wav"
    with caplog.at_level(logging.INFO):
        result = _invoke(
            "--dry",
            "-l", "english",
            "-o", str(out),
            "--no-normalize",
            "--subtitles", "vtt",
            _T8_TEXT,
        )

    assert result.exit_code == 0
    assert "skipping subtitles" in caplog.text
    assert not (tmp_path / "out.vtt").exists()
    assert not out.exists()  # dry never opens a sink


# (h) an invalid --subtitles value: a clear error and a non-zero exit
# (code 1 - _fail raises typer.Exit(code=1); the house convention is to
# assert != 0), before any model work.
def test_h_invalid_subtitles_value_fails_with_code_1(tmp_path) -> None:
    out = tmp_path / "out.wav"
    result = _invoke("-l", "english", "-o", str(out), "--subtitles", "xyz", "hi")

    assert result.exit_code != 0
    assert "--subtitles" in _all_output(result)
    assert "'xyz'" in _all_output(result)
    assert not out.exists()


# (i) an invalid --subtitle-cues value: same (code 1, a clear message).
def test_i_invalid_subtitle_cues_value_fails_with_code_1(tmp_path) -> None:
    out = tmp_path / "out.wav"
    result = _invoke("-l", "english", "-o", str(out), "--subtitle-cues", "banana", "hi")

    assert result.exit_code != 0
    assert "--subtitle-cues" in _all_output(result)
    assert "'banana'" in _all_output(result)


# ---------------------------------------------------------------------------
# T3 (postproc) — per-stage CLI flags, --channels/--stereo-mode, and the
# --best/--best-fast presets. The stage flags are tri-state (--pp-x/--no-pp-x,
# None = the preset's value) so a preset can be subtracted from; the
# acceptance's "unknown preset value" guard maps to the --best + --best-fast
# conflict (the presets are boolean flags). Audio wiring reuses the T8
# fake-model fixture; plan resolution is tested directly on the helper.
# ---------------------------------------------------------------------------


# [a] flag surface: every new flag is registered on the app (--help).
def test_t3_a_help_lists_the_postproc_flags(monkeypatch) -> None:
    monkeypatch.setenv("COLUMNS", "200")  # keep rich from ellipsizing labels
    result = _invoke("--help")

    assert result.exit_code == 0
    text = _all_output(result)
    for flag in (
        "--pp-dcblock",
        "--no-pp-dcblock",
        "--pp-hpf",
        "--no-pp-hpf",
        "--pp-level",
        "--no-pp-level",
        "--pp-clip",
        "--no-pp-clip",
        "--pp-limit",
        "--no-pp-limit",
        "--pp-deepfilter",
        "--channels",
        "--stereo-mode",
        "--best-fast",
    ):
        assert flag in text, f"{flag} missing from --help"


# [b] plan resolution: the tri-state merge, the disable-everything default
# (no plan at all -> byte-identical passthrough), and the preset interactions.
def test_t3_b_plan_resolution_matrix() -> None:
    from pocket_tts_stream.cli import _resolve_postproc_plan

    off = (None, None, None, None, None)
    # default invocation: no flags, no preset -> no plan at all
    assert (
        _resolve_postproc_plan(
            pp_flags=off, preset_all=False, channels=None, stereo_mode="dual"
        )
        is None
    )
    # one stage flag: only that stage, mono, no offline
    plan = _resolve_postproc_plan(
        pp_flags=(None, True, None, None, None),
        preset_all=False,
        channels=None,
        stereo_mode="dual",
    )
    assert plan is not None
    assert not plan.stereo and not plan.haas and not plan.offline
    assert plan.config is not None
    cfg = plan.config
    assert (cfg.dcblock, cfg.hpf, cfg.level, cfg.clip, cfg.limit) == (
        False,
        True,
        False,
        False,
        False,
    )
    # preset: every stage on + stereo; --no-pp-dcblock subtracts one
    plan = _resolve_postproc_plan(
        pp_flags=(False, None, None, None, None),
        preset_all=True,
        channels=None,
        stereo_mode="dual",
    )
    assert plan is not None
    assert plan.stereo and not plan.offline and not plan.haas
    assert plan.config is not None
    assert (
        plan.config.dcblock,
        plan.config.hpf,
        plan.config.level,
        plan.config.clip,
        plan.config.limit,
    ) == (False, True, True, True, True)
    # explicit --channels mono beats the preset's stereo; haas then has no effect
    plan = _resolve_postproc_plan(
        pp_flags=off, preset_all=True, channels="mono", stereo_mode="haas"
    )
    assert plan is not None
    assert not plan.stereo and plan.config is not None
    assert all(getattr(plan.config, f) for f in ("dcblock", "hpf", "level", "clip", "limit"))
    # stereo upmix without any DSP stage: a plan, no config
    plan = _resolve_postproc_plan(
        pp_flags=off, preset_all=False, channels="stereo", stereo_mode="haas"
    )
    assert plan is not None
    assert plan.stereo and plan.haas and plan.config is None


# [e] invalid --channels / --stereo-mode: clear _fail
# (exit 1) BEFORE the --dry return, and no sink is opened.
def test_t3_e_invalid_channels_value_fails_before_dry(tmp_path) -> None:
    out = tmp_path / "out.wav"
    result = _invoke("--dry", "--channels", "quad", "-o", str(out), "hi")

    assert result.exit_code != 0
    text = _all_output(result)
    assert "--channels" in text and "'quad'" in text
    assert not out.exists()


def test_t3_f_invalid_stereo_mode_value_fails_before_dry(tmp_path) -> None:
    out = tmp_path / "out.wav"
    result = _invoke("--dry", "--stereo-mode", "banana", "-o", str(out), "hi")

    assert result.exit_code != 0
    text = _all_output(result)
    assert "--stereo-mode" in text and "'banana'" in text
    assert not out.exists()


# [h] --dry keeps working with any postproc flag / preset (no plan work runs).
def test_t3_h_dry_paths_stay_green_with_postproc_flags(caplog) -> None:
    for argv in (
        ("--dry", "--pp-hpf", "hello"),
        ("--dry", "--pp-deepfilter", "hello"),
        ("--dry", "--best-fast", "hello"),
    ):
        result = _invoke(*argv)
        assert result.exit_code == 0, argv
        assert "run: (" in _all_output(result)


# [i] BYTE-IDENTITY (the default invocation): with no postproc flag the
# chunk iterator flows through unwrapped — no stage function is ever
# called, no state is built, and the mono sink receives the model's
# samples unchanged (0.5 -> int16 16383), frame count included.
def test_t3_i_default_invocation_wraps_nothing(monkeypatch, tmp_path, t8_model) -> None:
    import wave

    from pocket_tts_stream import cli

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("postproc must not run for the default invocation")

    monkeypatch.setattr(cli, "process_chunk", _boom)
    monkeypatch.setattr(cli, "upmix_dual", _boom)
    monkeypatch.setattr(cli, "upmix_haas", _boom)
    monkeypatch.setattr(cli, "PostprocState", _boom)

    out = tmp_path / "out.wav"
    result = _invoke("-l", "english", "-o", str(out), "--no-normalize", _T8_TEXT)

    assert result.exit_code == 0
    with wave.open(str(out)) as w:
        assert w.getnchannels() == 1
        assert w.getframerate() == 24000
        # spoken samples (48 + 6000 + 72) + the 4800-sample finalize tail
        assert w.getnframes() == 48 + 6000 + 72 + 4800
        first = np.frombuffer(w.readframes(1), dtype=np.int16)
    assert int(first[0]) == 16383  # 0.5 * 32767, truncated — untouched by DSP


# [j] the counter-proof: --pp-hpf DOES wrap the iterator — the DSP ran on
# every yielded chunk (including the pause silence) and the audio changed.
def test_t3_j_stage_flag_enables_the_chain(monkeypatch, tmp_path, t8_model) -> None:
    import wave

    from pocket_tts_stream import cli
    from pocket_tts_stream.postproc import PostprocState

    real_process_chunk = cli.process_chunk
    chunks_seen: list[int] = []

    def _spy(chunk: np.ndarray, state: PostprocState) -> np.ndarray:
        chunks_seen.append(int(np.asarray(chunk).size))
        return real_process_chunk(chunk, state)

    monkeypatch.setattr(cli, "process_chunk", _spy)

    out = tmp_path / "out.wav"
    result = _invoke("-l", "english", "-o", str(out), "--no-normalize", "--pp-hpf", _T8_TEXT)

    assert result.exit_code == 0
    # the T8 fake's chunk schedule: 24, 24 (run 0), 6000 (pause), 72 (run 2)
    assert chunks_seen == [24, 24, 6000, 72]
    with wave.open(str(out)) as w:
        assert w.getnframes() == 48 + 6000 + 72 + 4800
        first = np.frombuffer(w.readframes(1), dtype=np.int16)
    assert int(first[0]) != 16383  # the 70 Hz HPF reshaped the DC-ish constant


# [k] --best-fast writes a valid stereo WAV (2 ch, 24 kHz, mono sample count).
def test_t3_k_best_fast_writes_valid_stereo_wav(tmp_path, t8_model) -> None:
    import wave

    out = tmp_path / "out.wav"
    result = _invoke("-l", "english", "-o", str(out), "--no-normalize", "--best-fast", _T8_TEXT)

    assert result.exit_code == 0
    with wave.open(str(out)) as w:
        assert w.getnchannels() == 2
        assert w.getframerate() == 24000
        assert w.getsampwidth() == 2
        assert w.getnframes() == 48 + 6000 + 72 + 4800


# [l] explicit --channels mono beats the preset's implied stereo.
def test_t3_l_preset_channels_mono_override(tmp_path, t8_model) -> None:
    import wave

    out = tmp_path / "out.wav"
    result = _invoke(
        "-l",
        "english",
        "-o",
        str(out),
        "--no-normalize",
        "--best-fast",
        "--channels",
        "mono",
        _T8_TEXT,
    )

    assert result.exit_code == 0
    with wave.open(str(out)) as w:
        assert w.getnchannels() == 1


# [m] --stereo-mode haas with stereo: both channels written, the delayed
# right channel still starts at zero within the first sub-delay chunk.
def test_t3_m_haas_stereo_wav_has_delayed_right_channel(tmp_path, t8_model) -> None:
    import wave

    out = tmp_path / "out.wav"
    result = _invoke(
        "-l",
        "english",
        "-o",
        str(out),
        "--no-normalize",
        "--best-fast",
        "--stereo-mode",
        "haas",
        _T8_TEXT,
    )

    assert result.exit_code == 0
    with wave.open(str(out)) as w:
        assert w.getnchannels() == 2
        assert w.getnframes() == 48 + 6000 + 72 + 4800
        # first L/R frame: left is the DSP'd sample, right is the 288-sample
        # delayed copy (the first chunk is only 24 samples -> right = 0)
        first = np.frombuffer(w.readframes(1), dtype=np.int16)
    assert int(first[0]) != 0
    assert int(first[1]) == 0


# [n] stereo --pcm-out routes to the interleaved writer: 4 bytes per sample,
# L == R for the dual-mono preset.
def test_t3_n_stereo_pcm_out_writes_interleaved_pairs(monkeypatch) -> None:
    from pocket_tts_stream import cli

    model = FakeModel("english", [0.5])
    cache, _ = _make_cache({"english": model})
    _load(cache, "en")
    run = Run("audio", "en", ("state", "en"), "alba", None, "  hello  ", None)
    plan = cli._resolve_postproc_plan(
        pp_flags=(None, None, None, None, None),
        preset_all=True,
        channels=None,
        stereo_mode="dual",
    )
    assert plan is not None and plan.stereo

    sink = _PcmSink()
    monkeypatch.setattr(sys, "stdout", _FakeStdout(sink))

    cli._write_pcm([run], cache, None, 50, postproc=plan)

    data = sink.getvalue()
    assert len(data) % 4 == 0  # 2 channels x 2 bytes per mono sample
    samples = np.frombuffer(data, dtype=np.int16)
    assert samples.size >= 2
    assert int(samples[0]) == int(samples[1])  # dual-mono: L == R


# [o] the WAV sink wraps the PARALLEL source too (a fake parallel_source
# flows through the same postproc chain and the stereo mirror sink; a
# zero-length chunk passes through untouched).
def test_t3_o_wav_sink_wraps_a_parallel_source(tmp_path) -> None:
    import wave

    from pocket_tts_stream import cli

    def _fake_source(on_run_done) -> Iterator[np.ndarray]:
        assert on_run_done is not None
        on_run_done(0, 24)
        yield np.full(24, 0.5, dtype=np.float32)
        on_run_done(1, 0)
        yield np.zeros(0, dtype=np.float32)  # a 0-ms pause edge: passthrough

    plan = cli._resolve_postproc_plan(
        pp_flags=(None, None, None, None, None),
        preset_all=True,
        channels=None,
        stereo_mode="dual",
    )
    out = tmp_path / "out.wav"
    cache, _ = _make_cache({"english": FakeModel("english", [0.5])})

    cli._write_wav(str(out), [], cache, None, 50, parallel_source=_fake_source, postproc=plan)

    with wave.open(str(out)) as w:
        assert w.getnchannels() == 2
        assert w.getnframes() == 24 + 4800


# ---------------------------------------------------------------------------
# T5 (postproc) — the DeepFilterNet neural offline stage: the --pp-deepfilter
# flag, the exit-2 guard, and its plan-resolution semantics. The stage's own
# behavior (lazy import, warn-and-skip, delay-compensated length preservation)
# lives in test_offline.py.
# ---------------------------------------------------------------------------


# [a] --pp-deepfilter + --pcm-out: the neural stage is WAV-only too — exit 2
# with the conflict named, before any sink opens.
def test_t5_a_deepfilter_with_pcm_out_refused_exit_2(tmp_path) -> None:
    out = tmp_path / "out.wav"
    result = _invoke("--dry", "--pp-deepfilter", "--pcm-out", "-o", str(out), "hi")

    assert result.exit_code == 2
    text = _all_output(result)
    assert "--pp-deepfilter" in text
    assert "--pcm-out" in text
    assert "run: (" not in text
    assert not out.exists()


# [b] --pp-deepfilter + --parallel: same exit-2 refusal.
def test_t5_b_deepfilter_with_parallel_refused_exit_2(tmp_path) -> None:
    out = tmp_path / "out.wav"
    result = _invoke("--dry", "--pp-deepfilter", "--parallel", "2", "-o", str(out), "hi")

    assert result.exit_code == 2
    text = _all_output(result)
    assert "--pp-deepfilter" in text
    assert "--parallel" in text
    assert not out.exists()


# [c] plan resolution: --pp-deepfilter alone selects only the deepfilter
# stage (mono, no DSP config, plan kept alive).
def test_t5_c_plan_resolution_deepfilter_flags() -> None:
    from pocket_tts_stream.cli import _resolve_postproc_plan

    off = (None, None, None, None, None)
    plan = _resolve_postproc_plan(
        pp_flags=off,
        preset_all=False,
        channels=None,
        stereo_mode="dual",
        pp_deepfilter=True,
    )
    assert plan is not None
    assert plan.offline and plan.config is None and not plan.stereo
    assert plan.offline_selection == (("deepfilter", {}),)


# [d] the retired presets are gone: a clean usage error (never a traceback)
# for both the old --best name and the dropped --best-deepfilternet preset,
# while --best-fast stays registered.
def test_t5_d_best_flag_is_gone(tmp_path) -> None:
    out = tmp_path / "out.wav"
    for flag in ("--best", "--best-deepfilternet"):
        result = _invoke("--dry", flag, "-o", str(out), "hi")

        assert result.exit_code != 0, flag
        text = _all_output(result)
        assert "No such option" in text and flag in text  # clean usage error
        assert "Traceback" not in text
    assert not out.exists()
