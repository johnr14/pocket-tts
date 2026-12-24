"""Todo 7 — ``pocket_tts_stream.eval_cli``: the ``pocket-tts-eval`` entry.

Fully offline: ``run_eval`` is stubbed on the runner module (the CLI imports
it lazily inside the command, so the patch is picked up at call time) and
``ensure_eval_deps`` is stubbed to simulate a base install (missing extra)
or a present one. No network, no model download, no heavy import at module
top (asserted via a subprocess import probe and a meta-path blocker around
``--help``).

Flag-surface assertions follow the repo rule (AGENTS.md): assert flag
registration and exit codes, never help prose; ``COLUMNS=200`` is pinned so
rich does not ellipsize labels.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pocket_tts_stream.eval_cli import app
from pocket_tts_stream.eval_harness import runner as runner_module

# Real corpus constants (stdlib-only module) for the auto-select assertions.
from pocket_tts_stream.eval_harness.corpus import DEFAULT_PASSAGE, FR_ALTERNATE_PASSAGE
from pocket_tts_stream.eval_harness.metrics import Score
from pocket_tts_stream.eval_harness.runner import SampleResult


def _invoke(*argv: str):
    """Run the eval CLI in-process; return the click ``Result``."""
    return CliRunner().invoke(app, list(argv))


def _all_output(result) -> str:
    """stdout + stderr regardless of which click attribute they landed in."""
    parts = []
    for attr in ("output", "stdout", "stderr"):
        value = getattr(result, attr, None)
        if isinstance(value, str) and value:
            parts.append(value)
    return "\n".join(parts)


def _sample_result(name: str = "alba.wav") -> SampleResult:
    """One PASS-grade result so the happy-path run has something to print."""
    return SampleResult(
        sample=Path(name),
        name=name,
        log=Path("eval_out") / f"{Path(name).stem}.log",
        wav=Path("eval_out/audio") / f"{Path(name).stem}.wav",
        transcript="hello",
        score=Score(wer=0.0, cer=0.0, mispronounced=[], missing=[], extra=[], phrase_recall={}),
        language="english_2026-04_24l",
        seed=0,
        synthesis_s=0.0,
        transcribe_s=0.0,
        notes="",
    )


@pytest.fixture
def deps_present(monkeypatch):
    """Simulate the eval extra being installed (the probe becomes a no-op)."""
    import pocket_tts_stream.eval_harness as harness

    monkeypatch.setattr(harness, "ensure_eval_deps", lambda: None)


@pytest.fixture
def stub_run_eval(monkeypatch):
    """Replace ``runner.run_eval``; returns the recorded-calls list."""
    calls: list[dict] = []

    def fake_run_eval(
        samples,
        reference_text,
        language,
        outdir,
        transcriber,
        quiet=False,
        root=None,
        thread=1,
        model_size="small",
        transcriber_name="faster-whisper",
        force=False,
        high_validation=0,
        min_rating=None,
        best_fast=False,
        print_chunks=False,
    ):
        calls.append(
            {
                "samples": list(samples),
                "reference": reference_text,
                "language": language,
                "outdir": outdir,
                "transcriber": transcriber,
                "quiet": quiet,
                "root": root,
                "thread": thread,
                "model_size": model_size,
                "transcriber_name": transcriber_name,
                "force": force,
                "high_validation": high_validation,
                "min_rating": min_rating,
                "best_fast": best_fast,
                "print_chunks": print_chunks,
            }
        )
        return [_sample_result()]

    monkeypatch.setattr(runner_module, "run_eval", fake_run_eval)
    return calls


# ---------------------------------------------------------------------------
# [a] flag surface (--help, COLUMNS=200) + offline import discipline
# ---------------------------------------------------------------------------


def test_a_help_lists_the_eval_flags(monkeypatch) -> None:
    monkeypatch.setenv("COLUMNS", "200")  # keep rich from ellipsizing labels
    result = _invoke("--help")

    assert result.exit_code == 0
    text = _all_output(result)
    for flag in (
        "--text-file",
        "--language",
        "--model-size",
        "--outdir",
        "--transcriber",
        "--quiet",
        "--thread",
        "--force",
        "--high-validation",
        "--min-rating",
        "--best-fast",
        "--print-chunks",
    ):
        assert flag in text, f"{flag} missing from --help"
    # Plan OUT: no --json flag (the .log headers are the scriptable surface).
    assert "--json" not in text


def test_b_help_never_imports_heavy_deps(monkeypatch) -> None:
    """--help works with torch / jiwer / faster_whisper imports blocked."""
    blocked = ("torch", "jiwer", "faster_whisper")

    class _HeavyBlocker:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in blocked:
                raise ModuleNotFoundError(f"blocked in test: {name}", name=name)

    sys.meta_path.insert(0, _HeavyBlocker())
    try:
        result = _invoke("--help")
    finally:
        sys.meta_path.pop(0)
    assert result.exit_code == 0


def test_c_module_import_is_heavy_free() -> None:
    """A fresh interpreter imports eval_cli without any heavy dependency."""
    code = (
        "import sys; import pocket_tts_stream.eval_cli; "
        "heavy = [m for m in ('torch', 'jiwer', 'faster_whisper') if m in sys.modules]; "
        "assert not heavy, heavy"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# [b] exit codes: 2 on usage errors, 0 on warn-and-skip
# ---------------------------------------------------------------------------


def test_b1_missing_sample_path_exit_2(tmp_path) -> None:
    missing = tmp_path / "nope.wav"
    result = _invoke(str(missing))

    assert result.exit_code == 2
    assert str(missing) in _all_output(result)


def test_b2_missing_text_file_exit_2_names_path(tmp_path) -> None:
    sample = tmp_path / "alba.wav"
    sample.write_bytes(b"")
    missing = tmp_path / "passage.txt"
    result = _invoke(str(sample), "--text-file", str(missing))

    assert result.exit_code == 2
    assert str(missing) in _all_output(result)


def test_b3_empty_folder_exit_2_no_audio_files(tmp_path, deps_present) -> None:
    folder = tmp_path / "samples"
    folder.mkdir()
    outdir = tmp_path / "out"
    result = _invoke(str(folder), "--outdir", str(outdir))

    assert result.exit_code == 2
    assert "no audio files" in _all_output(result)
    # run_eval raises before mkdir: no output dirs on the failure path.
    assert not outdir.exists()


def test_b4_missing_extra_warn_and_skip_exit_0(tmp_path, monkeypatch) -> None:
    import pocket_tts_stream.eval_harness as harness

    def boom() -> None:
        raise ImportError(
            "the optional package 'jiwer' could not be imported "
            "(missing or a broken install; install the eval extra: uv sync --extra eval)"
        )

    monkeypatch.setattr(harness, "ensure_eval_deps", boom)
    sample = tmp_path / "alba.wav"
    sample.write_bytes(b"")
    result = _invoke(str(sample))

    assert result.exit_code == 0
    text = _all_output(result)
    assert "warning" in text
    assert "jiwer" in text
    assert "uv sync --extra eval" in text
    # The whole deliverable is skipped: no results on stdout.
    assert "score:" not in text


def test_b5_unknown_transcriber_exit_2(tmp_path, deps_present, stub_run_eval) -> None:
    sample = tmp_path / "alba.wav"
    sample.write_bytes(b"")
    result = _invoke(str(sample), "--transcriber", "banana")

    assert result.exit_code == 2
    assert "banana" in _all_output(result)
    assert stub_run_eval == []


def test_b6_bad_thread_exit_2_before_any_heavy_work(tmp_path, deps_present, stub_run_eval) -> None:
    sample = tmp_path / "alba.wav"
    sample.write_bytes(b"")
    for bad in ("0", "3", "4"):
        result = _invoke(str(sample), "--thread", bad)

        assert result.exit_code == 2, bad
        assert "thread" in _all_output(result)
    assert stub_run_eval == []  # rejected before run_eval or any download


# ---------------------------------------------------------------------------
# [d] todo 4: --high-validation 0|1|2 and --min-rating [N]
# ---------------------------------------------------------------------------


def _sample(tmp_path: Path) -> Path:
    path = tmp_path / "alba.wav"
    path.write_bytes(b"")
    return path


def test_d1_high_validation_default_and_levels(tmp_path, deps_present, stub_run_eval) -> None:
    sample = _sample(tmp_path)

    assert _invoke(str(sample)).exit_code == 0
    assert stub_run_eval[0]["high_validation"] == 0
    assert stub_run_eval[0]["min_rating"] is None

    for level in ("1", "2"):
        assert _invoke(str(sample), "--high-validation", level).exit_code == 0, level
    assert stub_run_eval[1]["high_validation"] == 1
    assert stub_run_eval[2]["high_validation"] == 2


def test_d2_bad_high_validation_exit_2_before_heavy_work(
    tmp_path, deps_present, stub_run_eval
) -> None:
    sample = _sample(tmp_path)
    for bad in ("3", "-1", "1.5", "abc", ""):
        result = _invoke(str(sample), "--high-validation", bad)

        assert result.exit_code == 2, bad
        text = _all_output(result)
        assert "error:" in text
        assert "high-validation" in text
    assert stub_run_eval == []  # rejected before run_eval or any download

    # Bare --high-validation has no value to parse: click's own exit-2 error.
    result = _invoke(str(sample), "--high-validation")
    assert result.exit_code == 2
    assert stub_run_eval == []


def test_d3_min_rating_four_shapes(tmp_path, deps_present, stub_run_eval) -> None:
    sample = _sample(tmp_path)
    shapes = [
        ([], None),
        (["--min-rating"], 6),
        (["--min-rating", "0"], 0),
        (["--min-rating", "10"], 10),
        (["--min-rating=7"], 7),
    ]
    for argv, expected in shapes:
        assert _invoke(str(sample), *argv).exit_code == 0, argv
        assert stub_run_eval[-1]["min_rating"] == expected, argv

    result = _invoke(str(sample), "--force", "--min-rating")
    assert result.exit_code == 0
    assert stub_run_eval[-1]["min_rating"] == 6


def test_d4_bad_min_rating_exit_2_before_heavy_work(tmp_path, deps_present, stub_run_eval) -> None:
    sample = _sample(tmp_path)
    for bad in ("11", "abc", "6.5", ""):
        result = _invoke(str(sample), "--min-rating", bad)

        assert result.exit_code == 2, bad
        text = _all_output(result)
        assert "error:" in text
        assert "min-rating" in text
    assert stub_run_eval == []  # rejected before run_eval or any download

    # A dash-leading token is not a value: the flag goes bare (= 6) and the
    # negative is rejected as an unknown option (click's own exit-2 error).
    for bad in ("-1", "-3"):
        result = _invoke(str(sample), "--min-rating", bad)

        assert result.exit_code == 2, bad
    assert stub_run_eval == []


def test_d5_non_en_language_with_high_validation_exit_2(
    tmp_path, deps_present, stub_run_eval
) -> None:
    """v1 EN-only validation: any non-EN --language with level >= 1 exits 2."""
    sample = _sample(tmp_path)
    for level in ("1", "2"):
        for lang in ("french_24l", "german_24l"):
            result = _invoke(str(sample), "--language", lang, "--high-validation", level)

            assert result.exit_code == 2, (lang, level)
            text = _all_output(result)
            assert "error:" in text
            assert "English" in text
    assert stub_run_eval == []


def test_d5b_non_en_refused_before_the_warn_and_skip_gate(tmp_path, monkeypatch) -> None:
    """The EN check is a usage error: it must fire before the dependency gate,
    so even a base install without the eval extra sees exit 2, not exit 0."""

    import pocket_tts_stream.eval_harness as harness

    def boom() -> None:
        raise ImportError(
            "the optional package 'jiwer' could not be imported "
            "(missing or a broken install; install the eval extra: uv sync --extra eval)"
        )

    monkeypatch.setattr(harness, "ensure_eval_deps", boom)
    sample = _sample(tmp_path)
    result = _invoke(str(sample), "--language", "french_24l", "--high-validation", "1")

    assert result.exit_code == 2
    text = _all_output(result)
    assert "error:" in text
    assert "warning:" not in text


def test_d6_both_flags_forwarded(tmp_path, deps_present, stub_run_eval) -> None:
    sample = _sample(tmp_path)

    result = _invoke(str(sample), "--high-validation", "1", "--min-rating", "8")

    assert result.exit_code == 0
    assert stub_run_eval[0]["high_validation"] == 1
    assert stub_run_eval[0]["min_rating"] == 8


def test_d7_best_fast_print_chunks_forwarded(tmp_path, deps_present, stub_run_eval) -> None:
    sample = _sample(tmp_path)

    assert _invoke(str(sample)).exit_code == 0
    assert stub_run_eval[0]["best_fast"] is False
    assert stub_run_eval[0]["print_chunks"] is False

    result = _invoke(str(sample), "--best-fast", "--print-chunks")

    assert result.exit_code == 0
    assert stub_run_eval[1]["best_fast"] is True
    assert stub_run_eval[1]["print_chunks"] is True


# ---------------------------------------------------------------------------
# [c] wiring: sample collection, reference selection, flag passthrough
# ---------------------------------------------------------------------------


def test_c1_file_run_passes_flags_through(tmp_path, deps_present, stub_run_eval) -> None:
    sample = tmp_path / "alba.wav"
    sample.write_bytes(b"")
    text_file = tmp_path / "passage.txt"
    text_file.write_text("custom passage", encoding="utf-8")
    outdir = tmp_path / "out"

    result = _invoke(
        str(sample),
        "--text-file",
        str(text_file),
        "--language",
        "english_2026-04_24l",
        "--model-size",
        "base",
        "--outdir",
        str(outdir),
        "--quiet",
    )

    assert result.exit_code == 0
    assert len(stub_run_eval) == 1
    call = stub_run_eval[0]
    assert call["samples"] == [sample]
    assert call["root"] is None  # single file: flat outdir layout
    assert call["reference"] == "custom passage"
    assert call["language"] == "english_2026-04_24l"
    assert call["outdir"] == outdir
    assert call["quiet"] is True
    # The real create_transcriber ran: model_size reached the backend.
    assert call["transcriber"]._model_size == "base"


def test_c2_folder_collection_sorted_audio_only(tmp_path, deps_present, stub_run_eval) -> None:
    folder = tmp_path / "samples"
    folder.mkdir()
    (folder / "b.wav").write_bytes(b"")
    (folder / "a.MP3").write_bytes(b"")  # case-insensitive extension match
    (folder / "notes.txt").write_text("ignore me", encoding="utf-8")
    (folder / "sub").mkdir()
    (folder / "sub" / "c.wav").write_bytes(b"")  # subdirectories are walked
    (folder / "sub" / "deep").mkdir()
    (folder / "sub" / "deep" / "d.ogg").write_bytes(b"")

    result = _invoke(str(folder))

    assert result.exit_code == 0
    call = stub_run_eval[0]
    assert call["samples"] == [
        folder / "a.MP3",
        folder / "b.wav",
        folder / "sub" / "c.wav",
        folder / "sub" / "deep" / "d.ogg",
    ]
    assert call["root"] == folder


def test_c3_default_reference_and_outdir(tmp_path, deps_present, stub_run_eval) -> None:
    sample = tmp_path / "alba.wav"
    sample.write_bytes(b"")

    result = _invoke(str(sample))

    assert result.exit_code == 0
    call = stub_run_eval[0]
    assert call["reference"] == DEFAULT_PASSAGE
    assert call["outdir"] == Path("./eval_out")
    assert call["quiet"] is False
    # Results stdout is run_eval's contract (pinned in test_eval_runner.py);
    # here we pin the CLI's own stderr completion diagnostic (non-quiet only).
    assert "results in" in _all_output(result)


def test_c4_french_alternate_autoselected(tmp_path, deps_present, stub_run_eval) -> None:
    sample = tmp_path / "alba.wav"
    sample.write_bytes(b"")

    result = _invoke(str(sample), "--language", "french_24l")

    assert result.exit_code == 0
    assert stub_run_eval[0]["reference"] == FR_ALTERNATE_PASSAGE


def test_c5_text_file_overrides_french_alternate(tmp_path, deps_present, stub_run_eval) -> None:
    sample = tmp_path / "alba.wav"
    sample.write_bytes(b"")
    text_file = tmp_path / "passage.txt"
    text_file.write_text("passage francais", encoding="utf-8")

    result = _invoke(str(sample), "--language", "french_24l", "--text-file", str(text_file))

    assert result.exit_code == 0
    assert stub_run_eval[0]["reference"] == "passage francais"


def test_c6_quiet_passthrough(tmp_path, deps_present, stub_run_eval) -> None:
    # Covered in c3; this test pins the --quiet flag plumbing explicitly.
    sample = tmp_path / "alba.wav"
    sample.write_bytes(b"")
    result = _invoke(str(sample), "--quiet")

    assert result.exit_code == 0
    assert stub_run_eval[0]["quiet"] is True


def test_c8_thread_default_and_passthrough(tmp_path, deps_present, stub_run_eval) -> None:
    sample = tmp_path / "alba.wav"
    sample.write_bytes(b"")

    assert _invoke(str(sample)).exit_code == 0
    assert stub_run_eval[0]["thread"] == 1  # sequential unless asked

    assert _invoke(str(sample), "--thread", "2").exit_code == 0
    assert stub_run_eval[1]["thread"] == 2


def test_force_flag_plumbing(tmp_path, deps_present, stub_run_eval) -> None:
    """--force reaches run_eval; default is False; real model-size/transcriber values pass."""
    sample = tmp_path / "alba.wav"
    sample.write_bytes(b"")

    assert _invoke(str(sample)).exit_code == 0
    assert stub_run_eval[0]["force"] is False
    assert stub_run_eval[0]["model_size"] == "small"
    assert stub_run_eval[0]["transcriber_name"] == "faster-whisper"

    assert _invoke(str(sample), "--force", "--model-size", "base").exit_code == 0
    assert stub_run_eval[1]["force"] is True
    assert stub_run_eval[1]["model_size"] == "base"
    assert stub_run_eval[1]["transcriber_name"] == "faster-whisper"


def test_derived_files_excluded(tmp_path, deps_present, stub_run_eval) -> None:
    """Derived WAVs the eval itself produced are never collected as samples."""
    folder = tmp_path / "samples"
    folder.mkdir()
    (folder / "alba.wav").write_bytes(b"")
    (folder / "alba-pocket_tts.wav").write_bytes(b"")
    (folder / "alba.confirm-seed1.wav").write_bytes(b"")
    (folder / "sub").mkdir()
    (folder / "sub" / "chipcoach.wav").write_bytes(b"")
    (folder / "sub" / "chipcoach.confirm-seed2.wav").write_bytes(b"")

    result = _invoke(str(folder))

    assert result.exit_code == 0
    assert stub_run_eval[0]["samples"] == [folder / "alba.wav", folder / "sub" / "chipcoach.wav"]


def test_c7_importlib_reimport_stays_stable() -> None:
    """The module re-imports cleanly (no import-time side effects)."""
    module = importlib.import_module("pocket_tts_stream.eval_cli")
    assert module.app is app
