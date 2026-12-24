"""Plan todo 7 — validation synthesis/scoring loop with worst-wins verdict.

Fully offline: the transcriber is a canned-text fake and
``synthesize_for_sample`` is stubbed on the synthesize module (the runner
imports it lazily inside ``run_eval``, so the patch is picked up at call
time). Proves: trigger scope (PASS/REVIEW main only), per-passage loop +
reserved WAV names, worst-wins overlay, per-passage confirm-seed flow,
resume-hit no-re-synthesis, and the ``_collect_samples`` reserved-name
exclusion. No log/stdout/table rendering (todo 8), no sidecar changes
(todo 10).
"""

from __future__ import annotations

import re
import wave
from pathlib import Path

import pytest
from conftest import FakeTranscriber

from pocket_tts_stream.eval_cli import _collect_samples
from pocket_tts_stream.eval_harness import runner, synthesize
from pocket_tts_stream.eval_harness.corpus import CLARA_PASSAGE, HARD_STRESS_PASSAGE

# A short main reference whose full transcript scores PASS (identical text).
REF = "I turn left and buy flour at the market."

# Clara's first sentence, dropped in the transcript while the rest survives:
# a whole-sentence drop that triggers the per-passage confirm flow.
CLARA_DROP = CLARA_PASSAGE.removeprefix(CLARA_PASSAGE.split("!")[0] + "! ")

# HARD_STRESS's opening clause dropped: a whole-sentence drop whose WER
# stays below the 15% FAIL band (4 of 116 words), so the unconfirmed-drop
# WARN tier is reachable in a stubbed test.
STRESS_DROP = HARD_STRESS_PASSAGE.removeprefix(HARD_STRESS_PASSAGE.split(";")[0] + "; ")

# A long reference with one short droppable sentence: dropping it leaves a
# low WER (2 of 30 words) so the unconfirmed-drop WARN tier is reachable.
WARN_REF = (
    "The harbor lights glow softly over the water every evening. "
    "Penguins eat fish. "
    "Morning fog rolls across the quiet streets until noon arrives."
)
WARN_TEXT = WARN_REF.replace("Penguins eat fish. ", "")


def _write_sample(path: Path) -> None:
    """A tiny valid 16-bit mono WAV (10 ms of silence)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x00\x00" * 240)


def _stub_synth(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, Path, int]]:
    """Replace ``synthesize_for_sample`` with a tiny-WAV writer; log its calls."""
    calls: list[tuple[str, str, Path, int]] = []

    def fake(
        sample,
        text,
        language="english_2026-04_24l",
        seed=0,
        *,
        out_wav,
        warnings=None,
        chunk_stats=None,
    ):
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b"\x00\x00" * 240)
        calls.append((str(sample), text, out_wav, seed))
        return out_wav

    monkeypatch.setattr(synthesize, "synthesize_for_sample", fake)
    return calls


def _setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str = "alba.wav",
    texts: dict[str, str] | None = None,
) -> tuple[Path, FakeTranscriber, list[tuple[str, str, Path, int]], Path]:
    """One-sample rig: tiny WAV, stubbed synth, keyed canned transcriber."""
    out = tmp_path / "eval"
    sample = tmp_path / "corpus" / name
    _write_sample(sample)
    calls = _stub_synth(monkeypatch)
    transcriber = FakeTranscriber(texts or {"alba": REF})
    return out, transcriber, calls, sample


def test_level0_no_validation(tmp_path, monkeypatch) -> None:
    """Level 0: no validation work, no model-field disturbance."""
    out, transcriber, calls, sample = _setup(tmp_path, monkeypatch)
    results = runner.run_eval(
        [sample], REF, "english_2026-04_24l", out, transcriber, high_validation=0
    )
    assert len(calls) == 1  # main synth only
    assert results[0].validation == []
    assert results[0].validated_from_cache is False
    assert results[0].final_verdict == "PASS"
    assert results[0].overall_wer == 0.0
    assert results[0].overall_cer == 0.0


def test_all_pass_level2(tmp_path, monkeypatch) -> None:
    """All-PASS main + validation: final PASS, per-passage scores present."""
    out, transcriber, calls, sample = _setup(
        tmp_path,
        monkeypatch,
        texts={
            "alba": REF,
            "alba-pocket_tts.clara": CLARA_PASSAGE,
            "alba-pocket_tts.hard-stress": HARD_STRESS_PASSAGE,
        },
    )
    results = runner.run_eval(
        [sample], REF, "english_2026-04_24l", out, transcriber, high_validation=2
    )
    result = results[0]
    assert [r.passage for r in result.validation] == ["clara", "hard-stress"]
    assert result.validation[0].score.wer == 0.0
    assert result.validation[1].score.wer == 0.0
    assert result.validation[0].verdict == "PASS"
    assert result.final_verdict == "PASS"
    assert result.overall_wer == 0.0
    assert result.overall_cer == 0.0
    assert result.ranking_wer_cer == (0.0, 0.0)
    assert result.validated_from_cache is False
    # Reserved WAV names next to the kept main WAV (no sidecar -> eval_out/audio/).
    assert result.validation[0].wav == out / "audio" / "alba-pocket_tts.clara.wav"
    assert result.validation[1].wav == out / "audio" / "alba-pocket_tts.hard-stress.wav"
    # Main + 2 validation synths, all at seed 0.
    assert len(calls) == 3
    assert all(seed == 0 for _, _, _, seed in calls)
    assert calls[1][1] == CLARA_PASSAGE
    assert calls[2][1] == HARD_STRESS_PASSAGE


def test_level1_only_clara(tmp_path, monkeypatch) -> None:
    """Level 1 synthesizes clara only."""
    out, transcriber, calls, sample = _setup(
        tmp_path, monkeypatch, texts={"alba": REF, "alba-pocket_tts.clara": CLARA_PASSAGE}
    )
    results = runner.run_eval(
        [sample], REF, "english_2026-04_24l", out, transcriber, high_validation=1
    )
    assert [r.passage for r in results[0].validation] == ["clara"]
    assert len(calls) == 2


def test_clara_fail_worst_wins(tmp_path, monkeypatch) -> None:
    """Main PASS + Clara FAIL (empty transcript) -> final FAIL, worst-wins."""
    out, transcriber, _calls, sample = _setup(
        tmp_path, monkeypatch, texts={"alba": REF, "alba-pocket_tts.clara": ""}
    )
    results = runner.run_eval(
        [sample], REF, "english_2026-04_24l", out, transcriber, high_validation=1
    )
    result = results[0]
    assert result.verdict == "PASS"  # main verdict untouched
    clara = result.validation[0]
    assert clara.verdict == "FAIL"  # WER 1.0 >= 15%
    assert result.final_verdict == "FAIL"
    assert result.overall_wer == 1.0
    assert result.overall_cer == pytest.approx(1.0)


def test_review_triggers_validation_warn_fail_do_not(tmp_path, monkeypatch) -> None:
    """REVIEW main triggers validation; WARN and FAIL mains never do."""
    review_ref = "I turn left and buy flour at the market."
    review_text = "I turn left and buy flour at the market uh"  # WER 11.1% REVIEW
    warn_text = WARN_TEXT  # whole-sentence drop, unconfirmed -> WARN
    fail_text = "I turn left"  # WER 66.7% -> FAIL

    # REVIEW triggers.
    out, transcriber, calls, sample = _setup(
        tmp_path, monkeypatch, texts={"alba": review_text, "alba-pocket_tts.clara": CLARA_PASSAGE}
    )
    results = runner.run_eval(
        [sample], review_ref, "english_2026-04_24l", out, transcriber, high_validation=1
    )
    assert results[0].verdict == "REVIEW"
    assert len(results[0].validation) == 1
    assert len(calls) == 2

    # WARN does not.
    out, transcriber, calls, sample = _setup(
        tmp_path, monkeypatch, texts={"alba": warn_text, "alba.confirm-seed1": WARN_REF}
    )
    results = runner.run_eval(
        [sample], WARN_REF, "english_2026-04_24l", out, transcriber, high_validation=2
    )
    assert results[0].verdict == "WARN"
    assert results[0].validation == []
    assert len(calls) == 2  # main + confirm seed only

    # FAIL does not.
    out, transcriber, calls, sample = _setup(tmp_path, monkeypatch, texts={"alba": fail_text})
    results = runner.run_eval(
        [sample], REF, "english_2026-04_24l", out, transcriber, high_validation=2
    )
    assert results[0].verdict == "FAIL"
    assert results[0].validation == []
    assert len(calls) == 1


def test_validation_drop_triggers_confirm(tmp_path, monkeypatch) -> None:
    """A validation-passage drop runs the per-passage confirm flow."""
    out, transcriber, calls, sample = _setup(
        tmp_path,
        monkeypatch,
        texts={
            "alba": REF,
            "alba-pocket_tts.clara": CLARA_PASSAGE,
            "alba-pocket_tts.hard-stress": STRESS_DROP,
            "alba-pocket_tts.hard-stress.confirm-seed1": HARD_STRESS_PASSAGE,
        },
    )
    results = runner.run_eval(
        [sample], REF, "english_2026-04_24l", out, transcriber, high_validation=2
    )
    stress = results[0].validation[1]
    assert stress.passage == "hard-stress"
    assert stress.confirm_seeds == [1]
    assert stress.confirm_results == ["clean"]
    assert stress.confirmed is False
    assert stress.verdict == "WARN"  # unconfirmed drop
    assert results[0].final_verdict == "WARN"
    # Confirm WAV uses the reserved per-passage name.
    confirm_call = calls[-1]
    assert confirm_call[2].name == "alba-pocket_tts.hard-stress.confirm-seed1.wav"
    assert confirm_call[3] == 1  # confirm seed


def test_validation_confirmed_drop_fails(tmp_path, monkeypatch) -> None:
    """A drop reproduced at the confirm seed is a per-passage FAIL."""
    out, transcriber, _calls, sample = _setup(
        tmp_path,
        monkeypatch,
        texts={
            "alba": REF,
            "alba-pocket_tts.clara": CLARA_PASSAGE,
            "alba-pocket_tts.hard-stress": STRESS_DROP,
            "alba-pocket_tts.hard-stress.confirm-seed1": STRESS_DROP,
        },
    )
    results = runner.run_eval(
        [sample], REF, "english_2026-04_24l", out, transcriber, high_validation=2
    )
    stress = results[0].validation[1]
    assert stress.confirm_results == ["dropped"]
    assert stress.confirmed is True
    assert stress.verdict == "FAIL"
    assert results[0].final_verdict == "FAIL"


def test_validation_confirm_synth_failure_keeps_warn(tmp_path, monkeypatch) -> None:
    """A confirm-synthesis infra failure keeps WARN with a note."""
    out, transcriber, _calls, sample = _setup(
        tmp_path,
        monkeypatch,
        texts={
            "alba": REF,
            "alba-pocket_tts.clara": CLARA_PASSAGE,
            "alba-pocket_tts.hard-stress": STRESS_DROP,
        },
    )

    def boom(sample, text, language="english_2026-04_24l", seed=0, *, out_wav, **kwargs):
        if seed != 0:
            raise RuntimeError("simulated confirm synthesis failure")
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b"\x00\x00" * 240)
        return out_wav

    monkeypatch.setattr(synthesize, "synthesize_for_sample", boom)
    results = runner.run_eval(
        [sample], REF, "english_2026-04_24l", out, transcriber, high_validation=2
    )
    stress = results[0].validation[1]
    assert stress.confirm_seeds == []
    assert stress.verdict == "WARN"
    assert "confirm-synthesis-failed" in stress.notes
    assert results[0].final_verdict == "WARN"


def test_full_resume_hit_skips_validation(tmp_path, monkeypatch, capsys) -> None:
    """Full resume hit: no re-synthesis, hydrated records, cache flag.

    Todo 8's writer emits the ``validation:`` section on the fresh run, so
    the rerun hits the todo-6 gate directly; ``_cached_hit`` hydrates the
    records from the log (the closed todo-7 seam).
    """
    out, transcriber, calls, sample = _setup(
        tmp_path, monkeypatch, texts={"alba": REF, "alba-pocket_tts.clara": CLARA_PASSAGE}
    )
    runner.run_eval([sample], REF, "english_2026-04_24l", out, transcriber, high_validation=1)
    assert len(calls) == 2
    log_text = (out / "alba.log").read_text(encoding="utf-8")
    assert "validation:\n  - passage: clara\n" in log_text
    assert "overall_verdict: PASS\n" in log_text
    capsys.readouterr()

    results = runner.run_eval(
        [sample], REF, "english_2026-04_24l", out, transcriber, high_validation=1
    )
    capsys.readouterr()
    assert len(calls) == 2  # no re-synthesis
    assert len(transcriber.calls) == 2
    result = results[0]
    assert result.validated_from_cache is True
    (clara,) = result.validation
    assert clara.passage == "clara"
    assert clara.verdict == "PASS"  # the log's parsed value (verdict_override)
    assert clara.verdict_override == "PASS"
    assert result.verdict == "PASS"
    assert result.final_verdict == "PASS"
    assert result.overall_wer == 0.0
    assert result.overall_cer == 0.0


def test_rating_skipped_never_validated(tmp_path, monkeypatch, capsys) -> None:
    """A rating-skipped sample never synthesizes, never validates."""
    out, transcriber, calls, sample = _setup(tmp_path, monkeypatch)
    sidecar = sample.with_suffix(".yaml")
    sidecar.write_text("user_rating: 3\n", encoding="utf-8")
    results = runner.run_eval(
        [sample], REF, "english_2026-04_24l", out, transcriber, high_validation=2, min_rating=6
    )
    capsys.readouterr()
    assert results == []
    assert calls == []
    assert transcriber.calls == []


def test_collect_samples_excludes_validation_names(tmp_path: Path) -> None:
    """Folder re-runs never collect the reserved validation WAV names."""
    folder = tmp_path / "corpus"
    for name in (
        "voice.wav",
        "voice-pocket_tts.wav",  # existing main-output rule
        "voice-pocket_tts.confirm-seed1.wav",  # existing confirm rule
        "voice-pocket_tts.clara.wav",  # new: validation passage
        "voice-pocket_tts.hard-stress.wav",  # new: validation passage
        "voice-pocket_tts.clara.confirm-seed1.wav",  # new: per-passage confirm
        "other.mp3",
    ):
        _write_sample(folder / name)
    collected = [p.name for p in _collect_samples(folder)]
    assert collected == ["other.mp3", "voice.wav"]


def test_sidecar_sample_validation_placement(tmp_path, monkeypatch) -> None:
    """Sidecar-bearing sample: validation WAVs sit next to the kept main WAV."""
    out, transcriber, _calls, sample = _setup(
        tmp_path,
        monkeypatch,
        texts={"alba": REF, "alba-pocket_tts": REF, "alba-pocket_tts.clara": CLARA_PASSAGE},
    )
    sample.with_suffix(".yaml").write_text("user_rating: 8\n", encoding="utf-8")
    results = runner.run_eval(
        [sample], REF, "english_2026-04_24l", out, transcriber, high_validation=1
    )
    kept = sample.with_name("alba-pocket_tts.wav")
    assert results[0].wav == kept
    assert results[0].validation[0].wav == sample.with_name("alba-pocket_tts.clara.wav")
    assert (sample.parent / "alba-pocket_tts.clara.wav").exists()


def test_thread2_validation_same_result(tmp_path, monkeypatch, capsys) -> None:
    """thread=2: validation runs in the drain pass, same records as thread=1."""
    texts = {
        "alba": REF,
        "alba-pocket_tts.clara": CLARA_PASSAGE,
        "alba-pocket_tts.hard-stress": HARD_STRESS_PASSAGE,
    }
    out1, t1, calls1, sample1 = _setup(tmp_path / "t1", monkeypatch, texts=texts)
    (r1,) = runner.run_eval(
        [sample1], REF, "english_2026-04_24l", out1, t1, high_validation=2, thread=2
    )
    capsys.readouterr()
    out2, t2, calls2, sample2 = _setup(tmp_path / "t2", monkeypatch, texts=texts)
    (r2,) = runner.run_eval(
        [sample2], REF, "english_2026-04_24l", out2, t2, high_validation=2, thread=1
    )
    capsys.readouterr()
    assert len(calls1) == len(calls2) == 3
    assert [rec.passage for rec in r1.validation] == [rec.passage for rec in r2.validation]
    assert [rec.verdict for rec in r1.validation] == [rec.verdict for rec in r2.validation]
    assert r1.final_verdict == r2.final_verdict == "PASS"


# ---------------------------------------------------------------------------
# Todo 12 — the default-off byte-identical proof.
#
# A stubbed folder run with ALL defaults (no high_validation / min_rating
# kwargs at all) must be validation-free and byte-identical to the
# pre-validation build. Covers:
#   (1) no `validation:` section in any .log,
#   (2) no `validation L` / `overall verdict` lines in captured stdout,
#   (3) no `*` worst marker in the ranking table,
#   (4) the default path == the explicit (min_rating=None, high_validation=0)
#       path: byte-identical stdout and logs (timings normalized — the only
#       nondeterminism), same code path, full equality.
# Point (5) — the only .log difference vs the pre-validation era is the
# fingerprint value (schema bumps: v1 -> v2 -> v3 -> v4, each a one-time cache
# invalidation; v3 split the fingerprint into level-independent fp_main +
# per-passage fps, v4 added the --best-fast postproc axis) — is owned by the T6 resume tests (the
# test_v2_fingerprint_log_misses_once / test_old_fingerprint_log_misses_once
# / test_level_change_revalidates_via_section_gate siblings in
# tests/test_eval_resume.py) and is NOT duplicated here. The
# rendering-identity half of the proof is the pre-existing golden tests in
# tests/test_eval_runner.py (test_log_is_byte_exact, EXPECTED_TABLE, ...),
# which pass unmodified at level 0.
# ---------------------------------------------------------------------------


def _normalize_timings(text: str) -> str:
    """Replace the wall-time values so byte-exact comparison stays deterministic."""
    text = re.sub(r"synthesis_s: [\d.]+", "synthesis_s: T", text)
    return re.sub(r"transcribe_s: [\d.]+", "transcribe_s: T", text)


def test_default_off_is_validation_free_and_byte_identical(tmp_path, monkeypatch, capsys) -> None:
    """All-defaults folder run: no validation anywhere, byte-identical output.

    Runs the same stubbed 4-sample corpus twice — once with every kwarg at
    its default (omitted entirely) and once with the explicit
    ``min_rating=None, high_validation=0`` — and asserts full byte equality
    of stdout and logs (wall-time values normalized), plus the absence of
    every validation-era artifact.
    """
    texts = {
        "alba": "I turn left and buy flour at the market.",
        "chipcoach": "I turn left and buy flour at the market uh",
        "coach": "I turn right and buy flour at the market.",
        "gps": "I turn left",
    }
    names = ("alba.wav", "chipcoach.wav", "coach.wav", "gps.wav")

    def run(root: Path, **kw) -> tuple[str, str, dict[str, str]]:
        out = root / "eval"
        corpus = root / "corpus"
        for name in names:
            _write_sample(corpus / name)
        _stub_synth(monkeypatch)
        transcriber = FakeTranscriber(texts)
        samples = [corpus / name for name in names]
        runner.run_eval(samples, REF, "english_2026-04_24l", out, transcriber, **kw)
        captured = capsys.readouterr()
        logs = {
            name: _normalize_timings((out / f"{name.removesuffix('.wav')}.log").read_text("utf-8"))
            for name in names
        }
        return captured.out, captured.err, logs

    # Pass 1: every kwarg omitted (the true default path).
    default_out, default_err, default_logs = run(tmp_path / "default")
    # Pass 2: the explicit level-0 shape.
    explicit_out, _explicit_err, explicit_logs = run(
        tmp_path / "explicit", high_validation=0, min_rating=None
    )

    # The only legitimate difference between the two runs is the tmp root
    # embedded in the `log:`/`audio:` path lines — normalize it away.
    default_out = default_out.replace(str(tmp_path / "default"), "<root>")
    explicit_out = explicit_out.replace(str(tmp_path / "explicit"), "<root>")
    default_logs = {
        k: v.replace(str(tmp_path / "default"), "<root>") for k, v in default_logs.items()
    }
    explicit_logs = {
        k: v.replace(str(tmp_path / "explicit"), "<root>") for k, v in explicit_logs.items()
    }

    # (4) default path == explicit path, byte-identical modulo nothing
    # beyond wall-time values (same code path, full equality).
    assert default_out == explicit_out
    assert default_logs == explicit_logs

    # (2) no validation lines in stdout.
    assert "validation L" not in default_out
    assert "overall verdict" not in default_out

    # (3) no `*` worst marker in the ranking table.
    table = default_out.rsplit("\n\n", 1)[-1]
    assert table.startswith("rank  sample")
    assert "*" not in table

    # (1) no `validation:` section in any .log, and no overall_* headers.
    for name, log_text in default_logs.items():
        assert "validation:" not in log_text, name
        assert "overall_wer:" not in log_text, name
        assert "overall_cer:" not in log_text, name
        assert "overall_verdict:" not in log_text, name

    assert default_out.count("=== ") == 4
    # Skip lines go to stderr, not stdout: their absence there proves the
    # fresh level-0 run processed every sample.
    assert "skipped (cached)" not in default_err
