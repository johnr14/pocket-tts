"""T3 — per-passage incremental resume PLANNING (plan eval-progress-ux).

Fully offline: ``synthesize_for_sample`` is stubbed on the synthesize
module (the runner imports it lazily inside ``run_eval``) and the
transcriber is the canned ``FakeTranscriber`` from conftest — no model is
ever loaded. These tests pin the planning matrix ``run_eval`` emits up
front: full hit, partial plan (main cached, some validation passages
missing/stale), promotion of an empty-missing decider result to the full
hit, WARN-main main-only resume, corrupt-log miss, and the ``--force``
bypass. The plans are observed through a ``_Planned`` construction spy —
a planning dump that never touches execution. Partial-plan CONSUMPTION
(synthesizing only ``partial_missing``, skipping the main re-synthesis)
is todo T4: until then a partial plan still re-processes fully at
execution, so the partial cases assert the plan fields and never
post-T4 synth counts.
"""

from __future__ import annotations

import wave
from pathlib import Path

import pytest
import yaml
from conftest import FakeTranscriber

from pocket_tts_stream.eval_harness import runner, synthesize
from pocket_tts_stream.eval_harness.corpus import CLARA_PASSAGE, HARD_STRESS_PASSAGE

REF = "I turn left and buy flour at the market."
LANGUAGE = "english_2026-04_24l"

# A two-sentence passage whose first sentence drops at seed 0 (3 words >=
# the drop threshold) while the confirm seed reproduces it cleanly: the
# WARN-main rig for the no-validation-warranted case.
WARN_REF = (
    "Penguins eat fish. "
    "The remarkable engineering achievement of modern bridge construction "
    "continues to inspire architects all across the entire world today."
)
DROPPED_SENTENCE = "Penguins eat fish."
DROPPER_TEXT = WARN_REF.removeprefix(DROPPED_SENTENCE + " ")

CLARA_FP = runner.compute_passage_fingerprint(
    REF, LANGUAGE, "small", "faster-whisper", "clara", CLARA_PASSAGE
)
STRESS_FP = runner.compute_passage_fingerprint(
    REF, LANGUAGE, "small", "faster-whisper", "hard-stress", HARD_STRESS_PASSAGE
)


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


def _plan_spy(monkeypatch: pytest.MonkeyPatch) -> list[runner._Planned]:
    """Record every ``_Planned`` built during ``run_eval`` (planning dump)."""
    plans: list[runner._Planned] = []
    real = runner._Planned

    def spy(**kwargs):
        planned = real(**kwargs)
        plans.append(planned)
        return planned

    monkeypatch.setattr(runner, "_Planned", spy)
    return plans


def _rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str = "alba.wav"):
    """One-sample rig: tiny WAV, stubbed synth, canned exact-match texts."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / name)
    calls = _stub_synth(monkeypatch)
    stem = name.removesuffix(".wav")
    transcriber = FakeTranscriber(
        {
            stem: REF,
            f"{stem}-pocket_tts.clara": CLARA_PASSAGE,
            f"{stem}-pocket_tts.hard-stress": HARD_STRESS_PASSAGE,
        }
    )
    return out, corpus / name, calls, transcriber


def test_full_hit_l2_log_at_l2(tmp_path, monkeypatch, capsys) -> None:
    """An L2-cached log rerun at L2 is a full hit: no synthesis, no partial."""
    out, sample, calls, transcriber = _rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    assert len(calls) == 3  # main + clara + hard-stress

    plans = _plan_spy(monkeypatch)
    results = runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    assert len(calls) == 3  # zero re-synthesis
    assert "skipped (cached): alba.wav" in captured.err
    (plan,) = plans
    assert plan.cached is not None
    assert plan.partial_result is None
    assert plan.partial_missing == []
    assert results[0].validated_from_cache is True


def test_main_only_hit_partial_plan_l0_log_at_l2(tmp_path, monkeypatch, capsys) -> None:
    """An L0-cached PASS log rerun at L2 plans a partial: both passages missing.

    The hydrated ``partial_result`` carries the cached main (verdict via the
    log's override, zeroed timings, no validation records — the L0 log has
    no sections). T4's drains synthesize exactly ``partial_missing`` — the
    main passage is never re-synthesized — and append the fresh records to
    the hydrated result.
    """
    out, sample, calls, transcriber = _rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=0)
    capsys.readouterr()
    assert len(calls) == 1  # main only

    plans = _plan_spy(monkeypatch)
    results = runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    (plan,) = plans
    assert plan.cached is None  # the full-hit contract is untouched on a partial
    assert plan.partial_missing == ["clara", "hard-stress"]
    partial = plan.partial_result
    assert partial is not None
    assert partial.verdict == "PASS"
    assert partial.transcript == REF
    assert partial.score.wer == 0.0
    assert partial.synthesis_s == 0.0 and partial.transcribe_s == 0.0
    assert "skipped (cached)" not in captured.err
    assert results[0].name == "alba.wav"
    # T4: exactly the two missing passages synthesize; the main never re-runs.
    new_texts = [text for _, text, _, _ in calls[1:]]
    assert new_texts == [CLARA_PASSAGE, HARD_STRESS_PASSAGE]
    assert REF not in new_texts
    # The fresh records landed on the hydrated result, in level order.
    assert [record.passage for record in results[0].validation] == ["clara", "hard-stress"]
    assert results[0].validated_from_cache is False  # full hits only
    # The re-written log carries both sections with fresh per-passage fps.
    log_text = (out / "alba.log").read_text(encoding="utf-8")
    assert f"    fingerprint: {CLARA_FP}\n" in log_text
    assert f"    fingerprint: {STRESS_FP}\n" in log_text
    assert "overall_verdict: PASS" in log_text


def test_l1_log_at_l2_partial_missing_hard_stress_only(tmp_path, monkeypatch, capsys) -> None:
    """An L1-cached log rerun at L2 plans a partial missing only hard-stress.

    T4: exactly one new synth call (hard-stress); the cached clara record
    is preserved in the re-written log with its original per-passage fp.
    """
    out, sample, calls, transcriber = _rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=1)
    capsys.readouterr()
    assert len(calls) == 2  # main + clara

    plans = _plan_spy(monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()

    (plan,) = plans
    assert plan.cached is None
    assert plan.partial_missing == ["hard-stress"]
    partial = plan.partial_result
    assert partial is not None
    # The plan's partial_result aliases the live result, so post-run it also
    # carries the fresh record; the hydrated clara record keeps its cached
    # identity (zeroed timing, cached transcript, log verdict).
    assert [record.passage for record in partial.validation] == ["clara", "hard-stress"]
    clara = partial.validation[0]
    assert clara.verdict == "PASS"
    assert clara.transcript == CLARA_PASSAGE
    assert clara.synthesis_s == 0.0
    # T4: only hard-stress synthesizes; clara's record survives the rewrite.
    new_texts = [text for _, text, _, _ in calls[2:]]
    assert new_texts == [HARD_STRESS_PASSAGE]
    log_text = (out / "alba.log").read_text(encoding="utf-8")
    assert f"    fingerprint: {CLARA_FP}\n" in log_text
    assert f"    fingerprint: {STRESS_FP}\n" in log_text


def test_l2_log_at_l1_promotes_to_full_hit(tmp_path, monkeypatch, capsys) -> None:
    """An L2-cached log rerun at L1: clara's fp matches, nothing missing.

    The empty-missing decider result routes to the EXISTING full-hit arm —
    never an empty-missing partial.
    """
    out, sample, calls, transcriber = _rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    assert len(calls) == 3

    plans = _plan_spy(monkeypatch)
    results = runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=1)
    captured = capsys.readouterr()

    assert len(calls) == 3  # no synthesis at all
    assert "skipped (cached): alba.wav" in captured.err
    (plan,) = plans
    assert plan.cached is not None
    assert plan.partial_result is None
    assert plan.partial_missing == []
    assert results[0].validated_from_cache is True
    # The full-hit hydration keeps every section the log carries.
    assert [record.passage for record in results[0].validation] == ["clara", "hard-stress"]


def test_stale_passage_fingerprint_marks_that_passage_missing(
    tmp_path, monkeypatch, capsys
) -> None:
    """A hand-edited per-passage fp bullet invalidates only that passage."""
    out, sample, calls, transcriber = _rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    assert len(calls) == 3

    log = out / "alba.log"
    text = log.read_text(encoding="utf-8")
    stale_line = f"    fingerprint: {CLARA_FP}\n"
    assert text.count(stale_line) == 1
    log.write_text(text.replace(stale_line, f"    fingerprint: {'f' * 64}\n"), encoding="utf-8")

    plans = _plan_spy(monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()

    (plan,) = plans
    assert plan.cached is None
    assert plan.partial_missing == ["clara"]
    partial = plan.partial_result
    assert partial is not None
    # The plan's partial_result aliases the live result: post-run it carries
    # the fresh clara record too; the untouched hard-stress record was
    # hydrated and survives the rewrite byte-stably.
    assert [record.passage for record in partial.validation] == ["hard-stress", "clara"]
    stress = partial.validation[0]
    assert stress.transcript == HARD_STRESS_PASSAGE
    assert stress.synthesis_s == 0.0
    # T4: only the stale passage re-synthesizes; the fresh one's record is
    # preserved byte-stably in the re-written log.
    new_texts = [text for _, text, _, _ in calls[3:]]
    assert new_texts == [CLARA_PASSAGE]
    log_text = (out / "alba.log").read_text(encoding="utf-8")
    assert f"    fingerprint: {CLARA_FP}\n" in log_text
    assert f"    fingerprint: {STRESS_FP}\n" in log_text


def test_warn_main_full_resume_on_main_hit_alone(tmp_path, monkeypatch, capsys) -> None:
    """A WARN main never validated: its main hit alone resumes at any level."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "dropper.wav")
    calls = _stub_synth(monkeypatch)
    transcriber = FakeTranscriber({"dropper": DROPPER_TEXT, "dropper.confirm-seed1": WARN_REF})
    sample = corpus / "dropper.wav"
    runner.run_eval([sample], WARN_REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    assert len(calls) == 2  # main + confirm seed; no validation passages ran

    plans = _plan_spy(monkeypatch)
    results = runner.run_eval([sample], WARN_REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    assert len(calls) == 2  # main hit alone resumed: zero re-synthesis
    assert "skipped (cached): dropper.wav" in captured.err
    (plan,) = plans
    assert plan.cached is not None
    assert plan.partial_result is None
    assert plan.partial_missing == []
    assert results[0].validated_from_cache is False  # never validated: main-only
    assert results[0].verdict == "WARN"


def test_corrupt_log_is_a_full_miss(tmp_path, monkeypatch, capsys) -> None:
    """A garbage log is a plain miss: full reprocess, never a crash."""
    out, sample, calls, transcriber = _rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    assert len(calls) == 3

    (out / "alba.log").write_bytes(b"\xff\xfe broken \x00")

    plans = _plan_spy(monkeypatch)
    results = runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    (plan,) = plans
    assert plan.cached is None
    assert plan.partial_result is None
    assert plan.partial_missing == []
    assert len(calls) == 6  # main + clara + hard-stress re-ran
    assert "skipped (cached)" not in captured.err
    assert results[0].name == "alba.wav"
    # The rewritten log self-heals with fresh sections.
    healed = (out / "alba.log").read_text(encoding="utf-8")
    assert f"    fingerprint: {CLARA_FP}\n" in healed
    assert f"    fingerprint: {STRESS_FP}\n" in healed


def test_force_bypasses_all_hit_computation(tmp_path, monkeypatch, capsys) -> None:
    """``--force`` at level 2 over a fully-cached sample: full reprocess."""
    out, sample, calls, transcriber = _rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    assert len(calls) == 3

    plans = _plan_spy(monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2, force=True)
    captured = capsys.readouterr()

    (plan,) = plans
    assert plan.cached is None
    assert plan.partial_result is None  # no partial hydration under --force
    assert plan.partial_missing == []
    assert len(calls) == 6  # everything re-synthesizes
    assert "skipped (cached)" not in captured.err


# ---------------------------------------------------------------------------
# T4 — partial-plan CONSUMPTION (both thread arms).
# ---------------------------------------------------------------------------


def test_partial_run_stdout_identical_thread1_vs_thread2(tmp_path, monkeypatch, capsys) -> None:
    """A partial run's stdout is byte-identical at thread=1 and thread=2."""
    stdout_blocks = []
    for thread in (1, 2):
        work = tmp_path / f"t{thread}"
        out, sample, calls, transcriber = _rig(work, monkeypatch)
        runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=0)
        capsys.readouterr()
        assert len(calls) == 1
        runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2, thread=thread)
        captured = capsys.readouterr()
        # The block's ``log:`` line embeds the absolute work-dir path, which
        # differs per iteration by construction — normalize before comparing.
        stdout_blocks.append(captured.out.replace(str(work), "<work>"))
        # Both arms synthesize exactly the two missing passages.
        assert len(calls) == 3
        assert REF not in [text for _, text, _, _ in calls[1:]]
    assert stdout_blocks[0] == stdout_blocks[1]
    assert "validation L1: clara" in stdout_blocks[0]
    assert "validation L2: hard-stress" in stdout_blocks[0]
    assert "overall verdict: PASS" in stdout_blocks[0]


def test_partial_run_keeps_main_wav_untouched(tmp_path, monkeypatch, capsys) -> None:
    """A partial run never rewrites the kept main WAV (hash before == after)."""
    out, sample, calls, transcriber = _rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=0)
    capsys.readouterr()
    wav = out / "audio" / "alba.wav"
    before = wav.read_bytes()

    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()

    assert wav.read_bytes() == before
    assert len(calls) == 3  # only the two validation passages re-synthesized


def test_warn_main_at_l2_over_cached_stays_full_resume(tmp_path, monkeypatch, capsys) -> None:
    """Regression pin: a WARN main at L2 over its cached log is a full hit."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "dropper.wav")
    calls = _stub_synth(monkeypatch)
    transcriber = FakeTranscriber({"dropper": DROPPER_TEXT, "dropper.confirm-seed1": WARN_REF})
    sample = corpus / "dropper.wav"
    runner.run_eval([sample], WARN_REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    assert len(calls) == 2

    plans = _plan_spy(monkeypatch)
    runner.run_eval([sample], WARN_REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    (plan,) = plans
    assert plan.cached is not None
    assert plan.partial_result is None
    assert plan.partial_missing == []
    assert len(calls) == 2  # no synthesis at all
    assert "skipped (cached): dropper.wav" in captured.err


def test_partial_rewritten_log_renders_chunks_none(tmp_path, monkeypatch, capsys) -> None:
    """Documented deviation: a partial re-written log renders ``chunks: <none>``.

    Chunk rows are not recoverable from the parsed log, so the re-written
    log's ``chunks:`` section is empty while stdout stays correct.
    """
    out, sample, _calls, transcriber = _rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=0)
    capsys.readouterr()
    fresh_log = (out / "alba.log").read_text(encoding="utf-8")
    assert "chunks:\n  - <none>" in fresh_log  # the stub emits no chunk rows

    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    partial_log = (out / "alba.log").read_text(encoding="utf-8")
    assert "chunks:\n  - <none>" in partial_log
    # The rest of the log stays complete: both validation sections + overalls.
    assert f"    fingerprint: {CLARA_FP}\n" in partial_log
    assert f"    fingerprint: {STRESS_FP}\n" in partial_log
    assert "overall_verdict: PASS" in partial_log
    # stdout renders the full block with validation lines.
    stdout = captured.out
    assert "validation L1: clara" in stdout
    assert "overall verdict: PASS" in stdout


# ---------------------------------------------------------------------------
# T5 — sidecar-source partial rescue (log absent/invalid + matching v3 sidecar).
# ---------------------------------------------------------------------------


def _sidecar_rig(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str = "alba.wav"
) -> tuple[Path, Path, list[tuple[str, str, Path, int]], FakeTranscriber, Path]:
    """The one-sample rig with a PRE-EXISTING sidecar (yaml-bearing layout).

    The kept main WAV moves next to the input as ``<stem>-pocket_tts.wav``
    (T4 placement), so the canned transcriber keys on the ``-pocket_tts``
    stems. The sidecar starts without a ``qa`` block; the first fresh run
    inscribes the current-shape v3 ``qa`` (validation entries included).
    """
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / name)
    sidecar = corpus / Path(name).with_suffix(".yaml")
    sidecar.write_text(
        yaml.safe_dump({"voice": name.removesuffix(".wav")}, sort_keys=False), encoding="utf-8"
    )
    calls = _stub_synth(monkeypatch)
    stem = name.removesuffix(".wav")
    transcriber = FakeTranscriber(
        {
            f"{stem}-pocket_tts": REF,
            f"{stem}-pocket_tts.clara": CLARA_PASSAGE,
            f"{stem}-pocket_tts.hard-stress": HARD_STRESS_PASSAGE,
        }
    )
    return out, corpus / name, calls, transcriber, sidecar


def test_sidecar_rescue_l1_sidecar_at_l2_synth_missing_only(tmp_path, monkeypatch, capsys) -> None:
    """Deleted log + v3 sidecar with an L1 entry at L2: only hard-stress runs.

    The sidecar-source partial hydrates main (cached transcript) + the
    present clara entry (empty transcript, zeroed timings, rescue note);
    the T4 drains synthesize exactly ``partial_missing``. The stdout block
    is full-shape (never the reduced yaml-only block) with the degraded
    ``confirm: cached`` line, and the re-written log gains ALL sections.
    """
    out, sample, calls, transcriber, sidecar = _sidecar_rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=1)
    capsys.readouterr()
    assert len(calls) == 2  # main + clara; the sidecar's qa carries the clara entry
    log = out / "alba.log"
    log.unlink()

    plans = _plan_spy(monkeypatch)
    results = runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    (plan,) = plans
    assert plan.cached is None  # a rescued partial never fires the full-hit arms
    assert plan.partial_missing == ["hard-stress"]
    partial = plan.partial_result
    assert partial is not None
    # The partial_result aliases the live result: post-run it also carries
    # the fresh hard-stress record; the hydrated clara record keeps its
    # sidecar identity (empty transcript, rescue note, cached verdict).
    assert [record.passage for record in partial.validation] == ["clara", "hard-stress"]
    clara = partial.validation[0]
    assert clara.transcript == ""  # the sidecar carries no per-passage transcript
    assert clara.synthesis_s == 0.0 and clara.transcribe_s == 0.0
    assert clara.notes == "transcript-not-cached (sidecar rescue)"
    assert clara.verdict == "PASS"
    assert partial.validation[1].transcript == HARD_STRESS_PASSAGE
    # The main is hydrated from qa (metrics + cached transcript), never re-synthesized.
    assert partial.transcript == REF
    assert partial.score.wer == 0.0
    assert partial.synthesis_s == 0.0 and partial.transcribe_s == 0.0
    # T4 drain: exactly hard-stress synthesizes.
    new_texts = [text for _, text, _, _ in calls[2:]]
    assert new_texts == [HARD_STRESS_PASSAGE]
    # Full-shape stdout (not the reduced yaml-only block): the confirm line
    # degrades to ``confirm: cached`` and both validation lines render.
    stdout = captured.out
    assert stdout.count("=== alba.wav ===") == 1
    assert "mispronounced (0):" in stdout
    assert "dropped (0):" in stdout
    assert "confirm: cached" in stdout
    assert "confirm: not-run" not in stdout
    assert "log: " in stdout
    assert "validation L1: clara" in stdout
    assert "validation L2: hard-stress" in stdout
    assert "overall verdict: PASS" in stdout
    assert results[0].validated_from_cache is False
    # The re-written log gained ALL sections: the hydrated empty-transcript
    # clara section renders without crash and carries the auditable marker.
    log_text = log.read_text(encoding="utf-8")
    assert f"    fingerprint: {CLARA_FP}\n" in log_text
    assert f"    fingerprint: {STRESS_FP}\n" in log_text
    assert "transcript-not-cached (sidecar rescue)" in log_text
    assert "overall_verdict: PASS" in log_text
    # The rescue never creates a sidecar: the existing one is only updated.
    assert sidecar.exists()


def test_sidecar_stale_entry_fp_counts_that_passage_missing(tmp_path, monkeypatch, capsys) -> None:
    """A stale per-entry fp marks that passage missing at any level.

    With the clara entry's fp stale, an L2 rerun counts BOTH passages
    missing (clara stale, hard-stress absent) while the main stays cached:
    both passages synthesize, the main never re-runs.
    """
    out, sample, calls, transcriber, sidecar = _sidecar_rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=1)
    capsys.readouterr()
    assert len(calls) == 2  # main + clara; the L1 sidecar carries the clara entry only
    data = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    assert data["qa"]["validation"][0]["passage"] == "clara"
    data["qa"]["validation"][0]["eval_fingerprint"] = "f" * 64
    sidecar.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    (out / "alba.log").unlink()

    plans = _plan_spy(monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()

    (plan,) = plans
    assert plan.cached is None
    assert plan.partial_missing == ["clara", "hard-stress"]
    partial = plan.partial_result
    assert partial is not None
    # The stale entry was NOT hydrated: post-run the records are exactly the
    # two fresh ones the drain appended (no duplicate sections in the log).
    assert [record.passage for record in partial.validation] == ["clara", "hard-stress"]
    assert all(record.notes == "" for record in partial.validation)
    assert len(calls) == 4  # both validation passages re-ran; the main did not
    new_texts = [text for _, text, _, _ in calls[2:]]
    assert new_texts == [CLARA_PASSAGE, HARD_STRESS_PASSAGE]
    assert REF not in new_texts
    # The re-written log self-heals with fresh fps for both passages.
    log_text = (out / "alba.log").read_text(encoding="utf-8")
    assert f"    fingerprint: {CLARA_FP}\n" in log_text
    assert f"    fingerprint: {STRESS_FP}\n" in log_text


def test_corrupt_sidecar_with_absent_log_is_a_full_miss(tmp_path, monkeypatch, capsys) -> None:
    """Garbage sidecar + absent log: plain miss, never a crash (tolerance)."""
    out, sample, calls, transcriber, sidecar = _sidecar_rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    assert len(calls) == 3
    (out / "alba.log").unlink()
    sidecar.write_bytes(b"\xff\xfe garbage \x00")

    plans = _plan_spy(monkeypatch)
    results = runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    (plan,) = plans
    assert plan.cached is None
    assert plan.partial_result is None
    assert plan.partial_missing == []
    assert len(calls) == 6  # main + clara + hard-stress re-ran
    assert "skipped (cached)" not in captured.err
    assert results[0].name == "alba.wav"


def test_no_sidecar_with_absent_log_is_a_full_miss(tmp_path, monkeypatch, capsys) -> None:
    """No rescue without a sidecar: full miss, and no sidecar is created."""
    out, sample, calls, transcriber = _rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    assert len(calls) == 3
    (out / "alba.log").unlink()

    plans = _plan_spy(monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    (plan,) = plans
    assert plan.cached is None
    assert plan.partial_result is None
    assert plan.partial_missing == []
    assert len(calls) == 6  # everything re-ran
    assert "skipped (cached)" not in captured.err
    # The rescue (and the whole eval) never creates a sidecar.
    assert not (tmp_path / "corpus" / "alba.yaml").exists()
