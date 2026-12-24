"""T1/T2/T4/T5 — resume fingerprints, skip engine, and the yaml sidecar path.

Fully offline: ``synthesize_for_sample`` is stubbed on the synthesize
module (the runner imports it lazily inside ``run_eval``) and the
transcriber is the canned ``FakeTranscriber`` from conftest — no model is
ever loaded. T1 pins the ``fingerprint:``/``source_sha256:`` log headers
and the old-format miss; T2 runs the same two-sample corpus twice: the
second pass synthesizes nothing, emits ``skipped (cached):`` lines on
stderr, and reproduces byte-identical stdout (blocks re-rendered from the
full-body log parse + the re-parsed ranking table), for both ``thread=1``
and ``thread=2``. T4 adds the yaml-sidecar skip source: placement of the
kept WAV as ``<stem>-pocket_tts.wav`` next to the input, the REDUCED
block for a yaml-only hit, and corrupt-yaml warn-and-reprocess. T5 adds
the sidecar inscription: the exact ``qa`` merge shape with unknown-key
preservation at both levels, the downgrade-only machine rating bands, and
the missing-pyyaml warn-and-skip.
"""

from __future__ import annotations

import hashlib
import re
import sys
import wave
from pathlib import Path

import pytest
import yaml
from conftest import FakeTranscriber

from pocket_tts_stream.eval_harness import runner, synthesize, yaml_sidecar
from pocket_tts_stream.eval_harness.corpus import CLARA_PASSAGE, HARD_STRESS_PASSAGE
from pocket_tts_stream.eval_harness.metrics import Score

REF = "I turn left and buy flour at the market."
LANGUAGE = "english_2026-04_24l"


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


def _result(log: Path, wav: Path) -> runner.SampleResult:
    score = Score(
        wer=0.0,
        cer=0.0,
        mispronounced=[],
        missing=[],
        extra=[],
        phrase_recall={},
        dropped_sentences=[],
    )
    return runner.SampleResult(
        sample=wav,
        name="alba.wav",
        log=log,
        wav=wav,
        transcript=REF,
        score=score,
        language=LANGUAGE,
        seed=runner.EVAL_SEED,
        synthesis_s=0.0,
        transcribe_s=0.0,
    )


def test_fingerprint_headers(tmp_path: Path) -> None:
    """_write_log emits fingerprint: + source_sha256: right after seed:."""
    sample = tmp_path / "corpus" / "alba.wav"
    _write_sample(sample)
    log = tmp_path / "eval" / "alba.log"
    wav = tmp_path / "eval" / "audio" / "alba.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    wav.write_bytes(b"RIFF")
    runner._write_log(_result(log, wav), REF, source_sha256=runner.sha256_file(sample))

    lines = log.read_text(encoding="utf-8").splitlines()
    seed_idx = lines.index("seed: 0")
    assert lines[seed_idx + 1] == (
        f"fingerprint: {runner.compute_eval_fingerprint(REF, LANGUAGE, 'small', 'faster-whisper')}"
    )
    assert (
        lines[seed_idx + 2] == f"source_sha256: {hashlib.sha256(sample.read_bytes()).hexdigest()}"
    )

    parsed = runner.parse_log_headers(log, "alba.wav")
    assert parsed is not None
    assert parsed["fingerprint"] == runner.compute_eval_fingerprint(
        REF, LANGUAGE, "small", "faster-whisper"
    )
    assert parsed["source_sha256"] == hashlib.sha256(sample.read_bytes()).hexdigest()
    assert parsed["wer"] == 0.0
    assert parsed["cer"] == 0.0
    assert parsed["verdict"] == "PASS"
    assert parsed["missed_D"] == 0
    assert parsed["dropped_bullets"] == 0


def test_fingerprint_stable_and_canonical() -> None:
    """Same inputs -> same hash; distinct input tuples never collide."""
    a = runner.compute_eval_fingerprint(REF, LANGUAGE, "small", "faster-whisper")
    b = runner.compute_eval_fingerprint(REF, LANGUAGE, "small", "faster-whisper")
    assert a == b
    assert re.fullmatch(r"[0-9a-f]{64}", a)

    # Delimited canonical encoding: ("ab", "c") and ("a", "bc") must not
    # collide (bare concatenation would give "abc" for both).
    assert runner.compute_eval_fingerprint("ab", "c", "small", "fw") != (
        runner.compute_eval_fingerprint("a", "bc", "small", "fw")
    )
    # Every fingerprinted input changes the hash.
    variants = [
        runner.compute_eval_fingerprint(REF + "!", LANGUAGE, "small", "faster-whisper"),
        runner.compute_eval_fingerprint(REF, "french", "small", "faster-whisper"),
        runner.compute_eval_fingerprint(REF, LANGUAGE, "base", "faster-whisper"),
        runner.compute_eval_fingerprint(REF, LANGUAGE, "small", "other"),
    ]
    assert len({a, *variants}) == 5


def test_old_log_no_fingerprint(tmp_path: Path) -> None:
    """A pre-T1 log (headers absent) yields None — never a false resume hit."""
    log = tmp_path / "eval" / "alba.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        "sample: alba.wav\n"
        f"reference: {REF}\n"
        f"language: {LANGUAGE}\n"
        "seed: 0\n"
        "audio: eval_out/audio/alba.wav\n"
        "wer: 4.2% (S1 D0 I1 of N9)\n"
        "cer: 1.1%\n"
        "verdict: PASS\n",
        encoding="utf-8",
    )

    assert runner.parse_log_headers(log, "alba.wav") is None


def test_sample_name_mismatch_miss(tmp_path, monkeypatch, capsys) -> None:
    """A log whose sample: names another sample is a miss, unit and end-to-end."""
    log = tmp_path / "eval" / "alba.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        "sample: chipcoach.wav\n"
        f"reference: {REF}\n"
        f"language: {LANGUAGE}\n"
        "seed: 0\n"
        f"fingerprint: {runner.compute_eval_fingerprint(REF, LANGUAGE, 'small', 'faster-whisper')}\n"
        "source_sha256: " + "a" * 64 + "\n"
        "audio: eval_out/audio/alba.wav\n"
        "wer: 4.2% (S1 D0 I1 of N9)\n"
        "cer: 1.1%\n"
        "verdict: PASS\n",
        encoding="utf-8",
    )

    assert runner.parse_log_headers(log, "alba.wav") is None
    assert runner.parse_log_headers(log, "chipcoach.wav") is not None

    # End-to-end: a valid-looking log for a DIFFERENT sample never blocks
    # alba's synthesis — the mismatch re-processes it.
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "alba.wav")
    calls = _stub_synth(monkeypatch)
    transcriber = FakeTranscriber({"alba": CHIPCOACH_TEXT})

    results = runner.run_eval([corpus / "alba.wav"], RESUME_REF, LANGUAGE, out, transcriber)

    captured = capsys.readouterr()
    assert len(calls) == 1
    assert "skipped (cached)" not in captured.err
    assert results[0].verdict == "PASS"


# ---------------------------------------------------------------------------
# T2 — default-on skip engine + re-parsed ranking rows
# ---------------------------------------------------------------------------

# Two-sample corpus over a two-sentence passage: the short sentence drops at
# seed 0 (3 words >= the drop threshold) while the long one survives, so WER
# = 3/21 (14.3%) stays under the 15% FAIL band and the confirm seed decides
# the tier (clean -> WARN). chipcoach carries a one-word "uh" extra (4.8%
# WER, PASS) — the item-list line the resumed block must reproduce. Neither
# sentence contains a navigation keyword, so keyword_recall stays empty.
RESUME_REF = (
    "Penguins eat fish. "
    "The remarkable engineering achievement of modern bridge construction "
    "continues to inspire architects all across the entire world today."
)
DROPPED_SENTENCE = "Penguins eat fish."
CHIPCOACH_TEXT = RESUME_REF + " uh"
DROPPER_TEXT = RESUME_REF.removeprefix(DROPPED_SENTENCE + " ")
RESUME_NAMES = ("chipcoach.wav", "dropper.wav")


def _resume_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Fresh two-sample rig: tiny WAVs, stubbed synth, canned transcriber.

    The canned texts include the todo-7 validation passages (chipcoach's
    PASS main validates all-PASS at level >= 1; dropper's WARN main never
    validates), so level-2 call counts stay explicit: chipcoach main +
    clara + hard-stress, dropper main + confirm seed.
    """
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    for name in RESUME_NAMES:
        _write_sample(corpus / name)
    calls = _stub_synth(monkeypatch)
    transcriber = FakeTranscriber(
        {
            "chipcoach": CHIPCOACH_TEXT,
            "dropper": DROPPER_TEXT,
            "dropper.confirm-seed1": RESUME_REF,
            "chipcoach-pocket_tts.clara": CLARA_PASSAGE,
            "chipcoach-pocket_tts.hard-stress": HARD_STRESS_PASSAGE,
        }
    )
    samples = [corpus / name for name in RESUME_NAMES]
    return out, calls, transcriber, samples


def _live_lines(err: str) -> list[str]:
    """stderr lines with tqdm bar frames stripped and timing averages masked.

    The T7 summaries share the stream; their wall-clock timing averages are
    masked to a fixed ``0.000s`` placeholder so the goldens stay exact."""
    masked = re.sub(r"avg (synthesis|transcribe) [0-9]+\.[0-9]+s", r"avg \1 0.000s", err)
    stripped = re.sub(r"\r[^\n\r]*?%[|#][^\n\r]*?\]", "", masked).splitlines()
    return [ln for ln in stripped if ln]  # bar close/refresh leaves stray empties


@pytest.mark.parametrize("thread", [1, 2])
def test_resume_skips_and_table_stable(tmp_path, monkeypatch, capsys, thread) -> None:
    """Second run: zero synth calls, skip lines on stderr, byte-identical stdout."""
    out, calls, transcriber, samples = _resume_setup(tmp_path, monkeypatch)

    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber, thread=thread)
    first = capsys.readouterr()
    first_out = first.out

    # The fresh pass synthesized both samples plus the dropper's confirm seed.
    assert len(calls) == 3
    assert len(transcriber.calls) == 3
    # The fresh stdout carries the full item lists and the confirm line the
    # resumed run must reproduce byte-for-byte.
    assert 'extra (1): "uh"' in first_out
    assert "dropped (1): Penguins eat fish." in first_out
    assert "confirm: seed 1 clean -> WARN" in first_out
    assert "rank  sample" in first_out  # the ranking table is there

    paths = [
        out / "chipcoach.log",
        out / "dropper.log",
        out / "audio" / "chipcoach.wav",
        out / "audio" / "dropper.wav",
    ]
    mtimes = {p: p.stat().st_mtime_ns for p in paths}

    results = runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber, thread=thread)
    captured = capsys.readouterr()

    # Exactly one skip line per sample plus the per-sample sidecar lines,
    # then the T7 pre/end summaries (all-cached: totals only).
    assert _live_lines(captured.err) == [
        "sidecar: none for chipcoach.wav (qa results not inscribed)",
        "skipped (cached): chipcoach.wav",
        "sidecar: none for dropper.wav (qa results not inscribed)",
        "skipped (cached): dropper.wav",
        "eval plan: 2 samples: 0 to-run, 2 full-cached, 0 partial-cached",
        "eval summary: 2 samples: 0 processed, 2 cached, 0 partial",
    ]
    # The stdout block + table re-render byte-identically from the log parse.
    assert captured.out == first_out
    # Log + WAV untouched (mtime preserved), zero extra synth/transcribe calls.
    assert {p: p.stat().st_mtime_ns for p in paths} == mtimes
    assert len(calls) == 3
    assert len(transcriber.calls) == 3
    # One result per sample, in processing order; the verdict is the log's
    # parsed value (override), never re-derived.
    assert [r.name for r in results] == ["chipcoach.wav", "dropper.wav"]
    assert results[1].verdict == "WARN"
    assert results[1].verdict_override == "WARN"


def test_resume_full_detail_block_byte_identical(tmp_path, monkeypatch, capsys) -> None:
    """Resume re-renders mispronounced items + phrase lines byte-identically."""
    ref = "I turn left and buy flour at the market."
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "alba.wav")
    _stub_synth(monkeypatch)
    # "flour" -> "flower": one substitution (WER 11.1% -> REVIEW), the
    # "turn left" phrase HITs while "flour" MISSes, no drops (confirm
    # not-run), and both nav keywords present -> no keywords-missing line.
    transcriber = FakeTranscriber({"alba": "I turn left and buy flower at the market."})
    sample = corpus / "alba.wav"

    runner.run_eval([sample], ref, LANGUAGE, out, transcriber)
    first = capsys.readouterr().out

    assert 'mispronounced (1): "flour" -> "flower"' in first
    assert (
        'phrase: "turn left" [HIT]  "rural" [MISS]  "Worcestershire" [MISS]'
        '  "flour" [MISS]  "bouquet" [MISS]  "sixth" [MISS]'
    ) in first
    assert "confirm: not-run" in first

    results = runner.run_eval([sample], ref, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()

    assert captured.out == first
    assert _live_lines(captured.err) == [
        "sidecar: none for alba.wav (qa results not inscribed)",
        "skipped (cached): alba.wav",
        "eval plan: 1 samples: 0 to-run, 1 full-cached, 0 partial-cached",
        "eval summary: 1 samples: 0 processed, 1 cached, 0 partial",
    ]
    assert results[0].verdict == "REVIEW"
    assert results[0].verdict_override == "REVIEW"
    assert results[0].score.mispronounced == [("flour", "flower")]
    assert results[0].score.phrase_recall["turn left"] is True
    assert results[0].score.phrase_recall["flour"] is False


def test_corrupt_log_reruns(tmp_path, monkeypatch, capsys) -> None:
    """One deleted character in a cached log's wer: line -> that sample re-runs."""
    out, calls, transcriber, samples = _resume_setup(tmp_path, monkeypatch)
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    capsys.readouterr()
    assert len(calls) == 3
    drop_log = out / "dropper.log"
    drop_wav = out / "audio" / "dropper.wav"
    mtimes = {p: p.stat().st_mtime_ns for p in (drop_log, drop_wav)}

    # Corrupt exactly one character of the wer: line (drop the "%") — the
    # header regex fails, so the resume check misses for chipcoach only.
    chip_log = out / "chipcoach.log"
    chip_log.write_text(
        re.sub(
            r"^(wer: [\d.]+)% ", r"\1 ", chip_log.read_text(encoding="utf-8"), flags=re.MULTILINE
        ),
        encoding="utf-8",
    )

    results = runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()

    # chipcoach re-processes through the full pipeline; dropper still skips.
    # Skip lines are decided and emitted up front (before any synthesis).
    assert _live_lines(captured.err) == [
        "sidecar: none for chipcoach.wav (qa results not inscribed)",
        "sidecar: none for dropper.wav (qa results not inscribed)",
        "skipped (cached): dropper.wav",
        "eval plan: 2 samples: 1 to-run, 1 full-cached, 0 partial-cached",
        "synthesizing chipcoach.wav ...",
        "transcribing chipcoach.wav ...",
        "eval summary: 2 samples: 1 processed, 1 cached, 0 partial",
        "main: avg synthesis 0.000s, avg transcribe 0.000s (n=1)",
    ]
    assert len(calls) == 4  # only chipcoach's seed-0 synthesis ran again
    assert len(transcriber.calls) == 4
    # Stdout: the fresh chipcoach block, then dropper's re-rendered block.
    out_text = captured.out
    assert out_text.index("=== chipcoach.wav ===") < out_text.index("=== dropper.wav ===")
    assert "confirm: seed 1 clean -> WARN" in out_text
    assert "rank  sample" in out_text
    # The corrupted log was rewritten; the skipped sample's files were not.
    assert chip_log.stat().st_mtime_ns > 0
    assert {p: p.stat().st_mtime_ns for p in (drop_log, drop_wav)} == mtimes
    assert [r.name for r in results] == ["chipcoach.wav", "dropper.wav"]


def test_truncated_warnings_header_reruns(tmp_path, monkeypatch, capsys) -> None:
    """A log truncated inside the warnings_no_eos header re-processes, never raises."""
    out, calls, transcriber, samples = _resume_setup(tmp_path, monkeypatch)
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    capsys.readouterr()
    assert len(calls) == 3
    drop_log = out / "dropper.log"
    drop_wav = out / "audio" / "dropper.wav"
    mtimes = {p: p.stat().st_mtime_ns for p in (drop_log, drop_wav)}

    # Truncate chipcoach's log right after "warnings_no_eos: " — every
    # required header still parses (the fingerprint check passes), but the
    # empty warning value must make the log unusable for re-rendering
    # (a miss that re-processes), never a ValueError out of run_eval.
    chip_log = out / "chipcoach.log"
    text = chip_log.read_text(encoding="utf-8")
    marker = "warnings_no_eos: "
    chip_log.write_text(text[: text.index(marker) + len(marker)], encoding="utf-8")

    assert runner.parse_log_headers(chip_log, "chipcoach.wav") is not None
    assert runner.parse_log_body(chip_log) is None

    results = runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()

    # chipcoach re-processes through the full pipeline; dropper still skips.
    # Skip lines are decided and emitted up front (before any synthesis).
    assert _live_lines(captured.err) == [
        "sidecar: none for chipcoach.wav (qa results not inscribed)",
        "sidecar: none for dropper.wav (qa results not inscribed)",
        "skipped (cached): dropper.wav",
        "eval plan: 2 samples: 1 to-run, 1 full-cached, 0 partial-cached",
        "synthesizing chipcoach.wav ...",
        "transcribing chipcoach.wav ...",
        "eval summary: 2 samples: 1 processed, 1 cached, 0 partial",
        "main: avg synthesis 0.000s, avg transcribe 0.000s (n=1)",
    ]
    assert len(calls) == 4  # only chipcoach's seed-0 synthesis ran again
    assert len(transcriber.calls) == 4
    out_text = captured.out
    assert out_text.index("=== chipcoach.wav ===") < out_text.index("=== dropper.wav ===")
    assert "rank  sample" in out_text
    # The truncated log was rewritten; the skipped sample's files were not.
    assert {p: p.stat().st_mtime_ns for p in (drop_log, drop_wav)} == mtimes
    assert [r.name for r in results] == ["chipcoach.wav", "dropper.wav"]


def test_force_reprocesses_everything(tmp_path, monkeypatch, capsys) -> None:
    """force=True ignores the cache: both samples synthesize again."""
    out, calls, transcriber, samples = _resume_setup(tmp_path, monkeypatch)
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    capsys.readouterr()
    assert len(calls) == 3

    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber, force=True)
    captured = capsys.readouterr()

    assert len(calls) == 6  # both seed-0 synths + the confirm seed again
    assert len(transcriber.calls) == 6
    assert "skipped (cached)" not in captured.err


def test_model_size_change_reruns(tmp_path, monkeypatch, capsys) -> None:
    """A different --model-size changes the fingerprint -> cached logs re-run."""
    out, calls, transcriber, samples = _resume_setup(tmp_path, monkeypatch)
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    capsys.readouterr()
    assert len(calls) == 3

    results = runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber, model_size="base")
    captured = capsys.readouterr()

    assert len(calls) == 6  # fingerprint mismatch: everything re-processes
    assert "skipped (cached)" not in captured.err
    # The real CLI values land on SampleResult, so the log's fingerprint is
    # computed from them (not the defaults).
    assert results[0].model_size == "base"
    log = (out / "chipcoach.log").read_text(encoding="utf-8")
    expected = runner.compute_eval_fingerprint(RESUME_REF, LANGUAGE, "base", "faster-whisper")
    assert f"fingerprint: {expected}\n" in log


def test_resume_quiet_single_file_score_line_only(tmp_path, monkeypatch, capsys) -> None:
    """Quiet single-file resume: only the parsed score: line, byte-identical."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "chipcoach.wav")
    _stub_synth(monkeypatch)
    transcriber = FakeTranscriber({"chipcoach": CHIPCOACH_TEXT})
    sample = corpus / "chipcoach.wav"

    runner.run_eval([sample], RESUME_REF, LANGUAGE, out, transcriber, quiet=True)
    first = capsys.readouterr().out

    runner.run_eval([sample], RESUME_REF, LANGUAGE, out, transcriber, quiet=True)
    captured = capsys.readouterr()

    assert first.startswith("score: WER ") and first.count("\n") == 1
    assert captured.out == first
    assert _live_lines(captured.err) == [
        "sidecar: none for chipcoach.wav (qa results not inscribed)",
        "skipped (cached): chipcoach.wav",
        "eval plan: 1 samples: 0 to-run, 1 full-cached, 0 partial-cached",
        "eval summary: 1 samples: 0 processed, 1 cached, 0 partial",
    ]


# ---------------------------------------------------------------------------
# T4 — yaml_sidecar: skip-check, -pocket_tts placement, reduced block
# ---------------------------------------------------------------------------

FINGERPRINT = runner.compute_eval_fingerprint(RESUME_REF, LANGUAGE, "small", "faster-whisper")


def _write_sidecar(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _qa_from_log(log: Path, name: str, source_sha256: str) -> dict:
    """A sidecar ``qa`` payload whose numbers match a fresh run's log."""
    headers = runner.parse_log_headers(log, name)
    assert headers is not None
    body = runner.parse_log_body(log)
    assert body is not None
    return {
        "eval_fingerprint": FINGERPRINT,
        "source_sha256": source_sha256,
        "metrics": {"wer": headers["wer"], "cer": headers["cer"]},
        "eval_counts": {
            "mispronounced": len(body["mispronounced"]),
            "missing": len(body["missing"]),
            "extra": len(body["extra"]),
            "dropped": headers["dropped_bullets"],
        },
        "eval_verdict": headers["verdict"],
    }


def test_read_eval_state_tolerant(tmp_path: Path) -> None:
    """find_sidecar never creates; read_eval_state is None on every bad shape."""
    sample = tmp_path / "s.wav"
    sidecar = tmp_path / "s.yaml"
    assert yaml_sidecar.find_sidecar(sample) is None
    assert not sidecar.exists()

    good = {
        "voice": "s",
        "qa": {
            "eval_fingerprint": "f" * 64,
            "source_sha256": "a" * 64,
            "metrics": {"wer": 0.048, "cer": 0.011},
            "eval_counts": {"mispronounced": 0, "missing": 0, "extra": 1, "dropped": 0},
            "eval_verdict": "PASS",
        },
    }
    _write_sidecar(sidecar, good)
    assert yaml_sidecar.find_sidecar(sample) == sidecar
    # T5 additive keys: a qa block without asr/validation reads as ""/[] (level-0 shape).
    assert yaml_sidecar.read_eval_state(sidecar) == {
        "eval_fingerprint": "f" * 64,
        "source_sha256": "a" * 64,
        "wer": 0.048,
        "cer": 0.011,
        "mispronounced": 0,
        "missing": 0,
        "extra": 1,
        "dropped": 0,
        "verdict": "PASS",
        "transcript": "",
        "validation": [],
    }

    def _missing(**replacements: object) -> None:
        data = {
            "qa": {k: v for k, v in good["qa"].items() if k not in replacements},
            **replacements,
        }
        _write_sidecar(sidecar, data)
        assert yaml_sidecar.read_eval_state(sidecar) is None

    _missing(eval_fingerprint=123)
    _missing(source_sha256=None)
    _missing(metrics="nope")
    _missing(eval_counts={"mispronounced": 0})
    _missing(eval_verdict="")
    _write_sidecar(sidecar, {"qa": {**good["qa"], "metrics": {"wer": True, "cer": 0.1}}})
    assert yaml_sidecar.read_eval_state(sidecar) is None

    sidecar.write_text("qa: [unclosed\n  broken: {", encoding="utf-8")
    assert yaml_sidecar.read_eval_state(sidecar) is None
    sidecar.write_text("- just\n- a\n- list\n", encoding="utf-8")
    assert yaml_sidecar.read_eval_state(sidecar) is None

    # No case games: exact with_suffix(".yaml") on the literal filename.
    upper = tmp_path / "SAMPLE.WAV"
    upper.write_bytes(b"")
    (tmp_path / "SAMPLE.yaml").write_text("qa: {}\n", encoding="utf-8")
    assert yaml_sidecar.find_sidecar(upper) == tmp_path / "SAMPLE.yaml"


@pytest.mark.parametrize("thread", [1, 2])
def test_yaml_only_reduced_block(tmp_path, monkeypatch, capsys, thread) -> None:
    """Sidecar hit with the log absent: REDUCED block + qa row, zero work."""
    out, calls, transcriber, samples = _resume_setup(tmp_path, monkeypatch)
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber, thread=thread)
    capsys.readouterr()
    assert len(calls) == 3

    chip_log = out / "chipcoach.log"
    chip_text = chip_log.read_text(encoding="utf-8")
    wer_match = re.search(r"^wer: ([\d.]+)% \(S(\d+) D(\d+) I(\d+)", chip_text, re.MULTILINE)
    cer_match = re.search(r"^cer: ([\d.]+)%", chip_text, re.MULTILINE)
    assert wer_match is not None and cer_match is not None
    source_sha = runner.sha256_file(tmp_path / "corpus" / "chipcoach.wav")
    sidecar = tmp_path / "corpus" / "chipcoach.yaml"
    _write_sidecar(
        sidecar, {"voice": "chipcoach", "qa": _qa_from_log(chip_log, "chipcoach.wav", source_sha)}
    )
    chip_log.unlink()
    dropper_paths = [out / "dropper.log", out / "audio" / "dropper.wav"]
    mtimes = {p: p.stat().st_mtime_ns for p in dropper_paths}
    sidecar_mtime = sidecar.stat().st_mtime_ns

    results = runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber, thread=thread)
    captured = capsys.readouterr()

    assert _live_lines(captured.err) == [
        f"sidecar: found {tmp_path / 'corpus' / 'chipcoach.yaml'}",
        "skipped (cached): chipcoach.wav",
        "sidecar: none for dropper.wav (qa results not inscribed)",
        "skipped (cached): dropper.wav",
        "eval plan: 2 samples: 0 to-run, 2 full-cached, 0 partial-cached",
        "eval summary: 2 samples: 0 processed, 2 cached, 0 partial",
    ]
    expected_block = "\n".join(
        [
            "=== chipcoach.wav ===",
            (
                f"score: WER {wer_match.group(1)}% (S{wer_match.group(2)}"
                f" D{wer_match.group(3)} I{wer_match.group(4)})"
                f"  CER {cer_match.group(1)}%   verdict: PASS"
            ),
            "dropped (0):",
            "confirm: cached",
            f"log: {chip_log}",
        ]
    )
    assert expected_block in captured.out
    assert captured.out.count("=== chipcoach.wav ===") == 1
    # The dropper's log hit still re-renders the FULL block.
    assert "confirm: seed 1 clean -> WARN" in captured.out
    # Ranking row from the sidecar qa (chipcoach's lower WER ranks first).
    table = captured.out[captured.out.index("rank  sample") :]
    assert re.search(r"^1\s+chipcoach\.wav\s", table, re.MULTILINE)
    assert re.search(r"^2\s+dropper\.wav\s", table, re.MULTILINE)
    # Zero extra synth/transcribe work; sidecar and dropper files untouched.
    assert len(calls) == 3
    assert len(transcriber.calls) == 3
    assert {p: p.stat().st_mtime_ns for p in dropper_paths} == mtimes
    assert sidecar.stat().st_mtime_ns == sidecar_mtime
    assert results[0].verdict_override == "PASS"
    assert results[0].verdict == "PASS"
    assert results[0].wav == tmp_path / "corpus" / "chipcoach-pocket_tts.wav"


def test_pocket_tts_placement(tmp_path, monkeypatch, capsys) -> None:
    """Sidecar-bearing sample: kept WAV next to the input, no audio-dir copy."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "alba.wav")
    _write_sample(corpus / "beep.wav")
    calls = _stub_synth(monkeypatch)
    transcriber = FakeTranscriber(
        {
            "alba-pocket_tts": DROPPER_TEXT,
            "alba-pocket_tts.confirm-seed1": RESUME_REF,
            "beep": CHIPCOACH_TEXT,
        }
    )
    # The sidecar has no eval qa, so the yaml check misses and the sample
    # runs fully — yet placement still applies because the file exists.
    _write_sidecar(corpus / "alba.yaml", {"voice": "alba", "qa": {"user_rating": 7}})
    samples = [corpus / "alba.wav", corpus / "beep.wav"]

    results = runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)

    keep = corpus / "alba-pocket_tts.wav"
    confirm = corpus / "alba-pocket_tts.confirm-seed1.wav"
    assert [call[2] for call in calls] == [keep, confirm, out / "audio" / "beep.wav"]
    assert keep.exists() and confirm.exists()
    assert not (out / "audio" / "alba.wav").exists()
    log_text = (out / "alba.log").read_text(encoding="utf-8")
    assert f"audio: {keep}\n" in log_text
    assert (out / "audio" / "beep.wav").exists()
    assert f"audio: {out / 'audio' / 'beep.wav'}\n" in (out / "beep.log").read_text()
    assert results[0].wav == keep
    assert results[0].verdict == "WARN"


def test_corrupt_yaml_reruns(tmp_path, monkeypatch, capsys) -> None:
    """Corrupt yaml + no log -> full re-process, exit 0, nothing escapes."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "chipcoach.wav")
    calls = _stub_synth(monkeypatch)
    transcriber = FakeTranscriber({"chipcoach-pocket_tts": CHIPCOACH_TEXT})
    (corpus / "chipcoach.yaml").write_text("qa: [unclosed\n  broken: {", encoding="utf-8")
    sample = corpus / "chipcoach.wav"

    results = runner.run_eval([sample], RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()

    assert len(calls) == 1
    assert "skipped (cached)" not in captured.err
    assert captured.out.startswith("=== chipcoach.wav ===")
    assert results[0].verdict == "PASS"

    # A corrupt sidecar must not break the log path either: with a valid
    # cached log the sample still skips through the log hit.
    log = out / "chipcoach.log"
    kept_wav = corpus / "chipcoach-pocket_tts.wav"
    mtimes = {p: p.stat().st_mtime_ns for p in (log, kept_wav)}
    results = runner.run_eval([sample], RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()
    assert _live_lines(captured.err) == [
        f"sidecar: found {corpus / 'chipcoach.yaml'}",
        "skipped (cached): chipcoach.wav",
        "eval plan: 1 samples: 0 to-run, 1 full-cached, 0 partial-cached",
        "eval summary: 1 samples: 0 processed, 1 cached, 0 partial",
    ]
    assert "confirm: not-run" in captured.out
    assert len(calls) == 1
    assert {p: p.stat().st_mtime_ns for p in (log, kept_wav)} == mtimes


# ---------------------------------------------------------------------------
# T5 — write_eval_yaml: qa merge + downgrade-only machine rating
# ---------------------------------------------------------------------------


def _payload(**overrides: object) -> dict:
    """A payload matching the runner's ``_qa_payload`` contract (REVIEW-ish)."""
    base = {
        "wer": 0.1428,
        "cer": 0.061,
        "asr_model": "faster-whisper:small",
        "asr_transcript": "hello world",
        "asr_language": LANGUAGE,
        "asr_audio": "/somewhere/alba-pocket_tts.wav",
        "eval_verdict": "REVIEW",
        "wer_fail": False,
        "wer_review": True,
        "drop_confirmed": False,
        "keyword_miss": False,
        "drop_present": False,
        "eval_counts": {"mispronounced": 3, "missing": 1, "extra": 2, "dropped": 0},
        "source_sha256": "a" * 64,
        "eval_fingerprint": "f" * 64,
        "notes": "confirm: not-run",
    }
    return {**base, **overrides}


def test_yaml_merge_shape(tmp_path: Path) -> None:
    """Merge preserves unknown keys at BOTH levels + writes the exact qa shape."""
    sidecar = tmp_path / "alba.yaml"
    _write_sidecar(
        sidecar,
        {
            "voice": "alba",
            "license": "CC0",
            "user_rating": 7,
            "qa": {"user_note": "keep me", "eval_verdict": "STALE"},
        },
    )
    yaml_sidecar.write_eval_yaml(sidecar, _payload())
    data = yaml.safe_load(sidecar.read_text(encoding="utf-8"))

    # Unknown top-level keys and unknown qa sub-keys survive verbatim.
    assert data["voice"] == "alba"
    assert data["license"] == "CC0"
    qa = data["qa"]
    assert qa["user_note"] == "keep me"

    assert qa["metrics"] == {"wer": 0.1428, "cer": 0.061}
    assert qa["asr"] == {
        "model": "faster-whisper:small",
        "transcript": "hello world",
        "language": LANGUAGE,
        "audio": "/somewhere/alba-pocket_tts.wav",
    }
    assert qa["eval_verdict"] == "REVIEW"
    # Plain mapped tier only — REVIEW reads WARN, causes in warn_tokens.
    assert qa["verdict"] == "WARN"
    assert qa["warn_tokens"] == ["eval-wer-review"]
    assert qa["fail_tokens"] == []
    assert qa["eval_counts"] == {"mispronounced": 3, "missing": 1, "extra": 2, "dropped": 0}
    assert qa["source_sha256"] == "a" * 64
    assert qa["eval_fingerprint"] == "f" * 64
    assert qa["notes"] == "confirm: not-run"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?\+00:00", qa["analyzed_at"])
    assert qa["thresholds"] == "eval-tiers:REVIEW_WER_ABOVE=0.10,FAIL_WER_ABOVE=0.15"
    # Machine rating 4 downgrades the human's 7 (raw wer 0.1428 in the band).
    assert data["user_rating"] == 4

    # FAIL with both causes: fixed token order, empty warn_tokens.
    both = tmp_path / "both.yaml"
    _write_sidecar(both, {"qa": {}})
    yaml_sidecar.write_eval_yaml(
        both, _payload(eval_verdict="FAIL", wer_fail=True, drop_confirmed=True)
    )
    qa = yaml.safe_load(both.read_text(encoding="utf-8"))["qa"]
    assert qa["verdict"] == "FAIL"
    assert qa["fail_tokens"] == ["eval-wer-fail", "eval-drop-confirmed"]
    assert qa["warn_tokens"] == []

    # keyword-miss REVIEW at low WER: verdict WARN + keyword token only, and
    # the rating stays untouched (wer <= 0.10 band).
    kw = tmp_path / "kw.yaml"
    _write_sidecar(kw, {"user_rating": 7, "qa": {}})
    yaml_sidecar.write_eval_yaml(
        kw, _payload(wer=0.048, eval_verdict="REVIEW", wer_review=False, keyword_miss=True)
    )
    data = yaml.safe_load(kw.read_text(encoding="utf-8"))
    assert data["qa"]["verdict"] == "WARN"
    assert data["qa"]["warn_tokens"] == ["eval-keyword-miss"]
    assert data["qa"]["fail_tokens"] == []
    assert data["user_rating"] == 7

    # PASS: bare tier, both token lists present and empty (never None).
    passed = tmp_path / "passed.yaml"
    _write_sidecar(passed, {"qa": {}})
    yaml_sidecar.write_eval_yaml(passed, _payload(eval_verdict="PASS", wer_review=False))
    qa = yaml.safe_load(passed.read_text(encoding="utf-8"))["qa"]
    assert qa["verdict"] == "PASS"
    assert qa["warn_tokens"] == [] and qa["fail_tokens"] == []

    # Unconfirmed-drop WARN tier: eval-drop-warn fires.
    warned = tmp_path / "warned.yaml"
    _write_sidecar(warned, {"qa": {}})
    yaml_sidecar.write_eval_yaml(
        warned, _payload(eval_verdict="WARN", drop_present=True, wer_review=False)
    )
    qa = yaml.safe_load(warned.read_text(encoding="utf-8"))["qa"]
    assert qa["verdict"] == "WARN"
    assert qa["warn_tokens"] == ["eval-drop-warn"]


def test_rating_bands() -> None:
    """The 0.10/0.15 band matrix + downgrade-only semantics, raw fractions."""

    def band(wer: float, existing: object) -> dict:
        data: dict = {"qa": {"notes": ""}}
        if existing is not None:
            data["user_rating"] = existing
        yaml_sidecar.apply_machine_rating(data, wer)
        return data

    # Absent rating: the machine value is written in both bands.
    assert band(0.149, None)["user_rating"] == 4
    assert band(0.16, None)["user_rating"] == 0
    # Exactly 0.10 untouched (REVIEW_WER_ABOVE is a strict >): even absent
    # stays absent.
    assert "user_rating" not in band(0.10, None)
    assert band(0.10, 9)["user_rating"] == 9
    # Exactly 0.15 -> 0 (FAIL_WER_ABOVE is >=), downgrading even a 10.
    assert band(0.15, 10)["user_rating"] == 0
    # Downgrade-only: machine applies only when lower than the existing int.
    assert band(0.11, 5)["user_rating"] == 4
    assert band(0.16, 3)["user_rating"] == 0
    # Human curation wins ties and up: 4 stays 4, 2 stays 2, 0 stays 0.
    assert band(0.11, 4)["user_rating"] == 4
    assert band(0.11, 2)["user_rating"] == 2
    assert band(0.16, 0)["user_rating"] == 0
    # Non-int present (str, bool): untouched + noted.
    rated = band(0.11, "great")
    assert rated["user_rating"] == "great"
    assert "user_rating untouched" in rated["qa"]["notes"]
    flagged = band(0.11, True)
    assert flagged["user_rating"] is True
    assert "user_rating untouched" in flagged["qa"]["notes"]


def test_yaml_dep_warnskip(tmp_path, monkeypatch, capsys) -> None:
    """Missing pyyaml: eval completes, one stderr warning, sidecar untouched."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "alba.wav")
    _stub_synth(monkeypatch)
    transcriber = FakeTranscriber({"alba-pocket_tts": CHIPCOACH_TEXT})
    sidecar = corpus / "alba.yaml"
    original = "voice: alba\nuser_rating: 7\n"
    sidecar.write_text(original, encoding="utf-8")
    # None in sys.modules makes the lazy `import yaml` raise ImportError.
    monkeypatch.setitem(sys.modules, "yaml", None)

    results = runner.run_eval([corpus / "alba.wav"], RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()

    assert results[0].verdict == "PASS"
    assert captured.out.startswith("=== alba.wav ===")
    warnings = [line for line in captured.err.splitlines() if "warning:" in line]
    assert len(warnings) == 1 and warnings[0].startswith("warning: pocket-tts-eval yaml skipped")
    assert sidecar.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("thread", [1, 2])
def test_fresh_run_inscribes_sidecar(tmp_path, monkeypatch, capsys, thread) -> None:
    """Fresh run inscribes the sidecar; skipped runs never touch it."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "chipcoach.wav")
    _stub_synth(monkeypatch)
    transcriber = FakeTranscriber({"chipcoach-pocket_tts": CHIPCOACH_TEXT})
    sidecar = corpus / "chipcoach.yaml"
    _write_sidecar(
        sidecar,
        {"voice": "chipcoach", "human_note": "keep me", "user_rating": 7, "qa": {"stale": True}},
    )
    sample = corpus / "chipcoach.wav"

    results = runner.run_eval([sample], RESUME_REF, LANGUAGE, out, transcriber, thread=thread)
    captured = capsys.readouterr()

    assert results[0].verdict == "PASS"
    data = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    assert data["voice"] == "chipcoach"
    assert data["human_note"] == "keep me"
    qa = data["qa"]
    # chipcoach carries one extra word (WER ~4.5%, PASS) — the rating band
    # (<= 0.10) leaves the human's 7 untouched.
    assert data["user_rating"] == 7
    assert qa["stale"] is True
    assert qa["eval_verdict"] == "PASS" and qa["verdict"] == "PASS"
    assert qa["warn_tokens"] == [] and qa["fail_tokens"] == []
    assert qa["eval_counts"] == {"mispronounced": 0, "missing": 0, "extra": 1, "dropped": 0}
    assert qa["asr"]["model"] == "faster-whisper:small"
    assert qa["asr"]["language"] == LANGUAGE
    assert qa["asr"]["audio"] == str(corpus / "chipcoach-pocket_tts.wav")
    assert qa["source_sha256"] == runner.sha256_file(sample)
    assert qa["eval_fingerprint"] == FINGERPRINT
    # Main-only run (level 0): the additive keys carry no validation and
    # overall == main (todo 10's always-emitted contract).
    assert qa["validation"] == []
    assert qa["overall_wer"] == qa["metrics"]["wer"]
    assert qa["overall_cer"] == qa["metrics"]["cer"]

    # The inscribed sidecar is a valid T4 skip hit; the second run skips
    # and never re-inscribes (sidecar byte-identical).
    state = yaml_sidecar.read_eval_state(sidecar)
    assert state is not None and state["eval_fingerprint"] == FINGERPRINT
    inscribed = sidecar.read_text(encoding="utf-8")
    second = runner.run_eval([sample], RESUME_REF, LANGUAGE, out, transcriber, thread=thread)
    captured = capsys.readouterr()
    assert _live_lines(captured.err) == [
        f"sidecar: found {sidecar}",
        "skipped (cached): chipcoach.wav",
        "eval plan: 1 samples: 0 to-run, 1 full-cached, 0 partial-cached",
        "eval summary: 1 samples: 0 processed, 1 cached, 0 partial",
    ]
    assert second[0].verdict == "PASS"
    assert sidecar.read_text(encoding="utf-8") == inscribed
    assert len(transcriber.calls) == 1


def test_sidecar_announced_on_stderr(tmp_path, monkeypatch, capsys) -> None:
    """Planning announces each detected sidecar on stderr; silence when none."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "alba.wav")
    _write_sample(corpus / "beep.wav")
    _stub_synth(monkeypatch)
    transcriber = FakeTranscriber({"alba-pocket_tts": CHIPCOACH_TEXT, "beep": CHIPCOACH_TEXT})
    sidecar = corpus / "alba.yaml"
    _write_sidecar(sidecar, {"voice": "alba", "qa": {"user_rating": 7}})
    samples = [corpus / "alba.wav", corpus / "beep.wav"]

    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()

    # Exactly one announcement, for the sidecar-bearing sample only, and
    # stdout stays results-only.
    sidecar_lines = [ln for ln in captured.err.splitlines() if ln.startswith("sidecar: found ")]
    assert sidecar_lines == [f"sidecar: found {sidecar}"]
    assert "sidecar:" not in captured.out

    # No sidecar anywhere -> no announcement at all.
    sidecar.unlink()
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()
    assert not any(ln.startswith("sidecar: found ") for ln in captured.err.splitlines())


# ---------------------------------------------------------------------------
# Per-sample inscription, skip-path backfill, missing-sidecar warning
# ---------------------------------------------------------------------------


def test_sidecar_inscribed_per_sample(tmp_path, monkeypatch, capsys) -> None:
    """An interrupt on sample 2 keeps sample 1's freshly inscribed qa block."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "alba.wav")
    _write_sample(corpus / "beep.wav")
    sidecar_a = corpus / "alba.yaml"
    sidecar_b = corpus / "beep.yaml"
    _write_sidecar(sidecar_a, {"voice": "alba"})
    _write_sidecar(sidecar_b, {"voice": "beep"})

    calls: list[str] = []

    def fake(sample, text, language=LANGUAGE, seed=0, *, out_wav, warnings=None):
        calls.append(str(sample))
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b"\x00\x00" * 240)
        return out_wav

    monkeypatch.setattr(synthesize, "synthesize_for_sample", fake)
    transcriber = FakeTranscriber({"alba-pocket_tts": CHIPCOACH_TEXT})
    samples = [corpus / "alba.wav", corpus / "beep.wav"]

    with pytest.raises(RuntimeError, match="interrupted"):
        runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)

    # alba completed and its sidecar carries the qa block even though the
    # run died on beep; beep's sidecar is untouched.
    qa = yaml.safe_load(sidecar_a.read_text(encoding="utf-8"))["qa"]
    assert qa["eval_verdict"] == "PASS"
    assert qa["eval_fingerprint"] == FINGERPRINT
    assert qa["source_sha256"] == runner.sha256_file(corpus / "alba.wav")
    assert "qa" not in yaml.safe_load(sidecar_b.read_text(encoding="utf-8"))


def test_skip_backfills_stale_sidecar(tmp_path, monkeypatch, capsys) -> None:
    """A log-hit skip heals a sidecar whose qa block is absent or stale."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "chipcoach.wav")
    _stub_synth(monkeypatch)
    transcriber = FakeTranscriber({"chipcoach-pocket_tts": CHIPCOACH_TEXT})
    sidecar = corpus / "chipcoach.yaml"
    _write_sidecar(sidecar, {"voice": "chipcoach", "human_note": "keep me"})
    sample = corpus / "chipcoach.wav"

    runner.run_eval([sample], RESUME_REF, LANGUAGE, out, transcriber)
    capsys.readouterr()
    assert yaml.safe_load(sidecar.read_text(encoding="utf-8"))["qa"]["eval_fingerprint"] == (
        FINGERPRINT
    )

    # Simulate the interrupted run: the log is current but the sidecar's
    # qa block is gone — the skip must restore it without re-synthesizing.
    _write_sidecar(sidecar, {"voice": "chipcoach", "human_note": "keep me"})
    mtime_before = sidecar.stat().st_mtime_ns

    results = runner.run_eval([sample], RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()

    assert _live_lines(captured.err) == [
        f"sidecar: found {sidecar}",
        "skipped (cached): chipcoach.wav",
        "eval plan: 1 samples: 0 to-run, 1 full-cached, 0 partial-cached",
        "eval summary: 1 samples: 0 processed, 1 cached, 0 partial",
    ]
    assert results[0].verdict == "PASS"
    assert sidecar.stat().st_mtime_ns > mtime_before
    data = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    assert data["voice"] == "chipcoach"
    assert data["human_note"] == "keep me"
    qa = data["qa"]
    assert qa["eval_fingerprint"] == FINGERPRINT
    assert qa["source_sha256"] == runner.sha256_file(sample)
    assert qa["eval_verdict"] == "PASS" and qa["verdict"] == "PASS"
    assert qa["eval_counts"] == {"mispronounced": 0, "missing": 0, "extra": 1, "dropped": 0}
    assert qa["asr"]["model"] == "faster-whisper:small"
    assert qa["asr"]["language"] == LANGUAGE
    assert qa["asr"]["audio"] == str(corpus / "chipcoach-pocket_tts.wav")
    assert qa["asr"]["transcript"] == CHIPCOACH_TEXT

    # A stale fingerprint heals too.
    _write_sidecar(sidecar, {"voice": "chipcoach", "qa": {**qa, "eval_fingerprint": "0" * 64}})
    runner.run_eval([sample], RESUME_REF, LANGUAGE, out, transcriber)
    capsys.readouterr()
    assert yaml.safe_load(sidecar.read_text(encoding="utf-8"))["qa"]["eval_fingerprint"] == (
        FINGERPRINT
    )

    # A sidecar whose qa already matches is NOT rewritten on the next skip.
    inscribed = sidecar.read_text(encoding="utf-8")
    runner.run_eval([sample], RESUME_REF, LANGUAGE, out, transcriber)
    capsys.readouterr()
    assert sidecar.read_text(encoding="utf-8") == inscribed


def test_missing_sidecar_warned(tmp_path, monkeypatch, capsys) -> None:
    """Every sidecar-less sample gets one `sidecar: none` stderr line."""
    out, _calls, transcriber, samples = _resume_setup(tmp_path, monkeypatch)

    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()

    # One line per sidecar-less sample, in sample order, during planning
    # (before any synthesis liveness), then the T7 pre/end summaries.
    assert _live_lines(captured.err) == [
        "sidecar: none for chipcoach.wav (qa results not inscribed)",
        "sidecar: none for dropper.wav (qa results not inscribed)",
        "eval plan: 2 samples: 2 to-run, 0 full-cached, 0 partial-cached",
        "synthesizing chipcoach.wav ...",
        "transcribing chipcoach.wav ...",
        "synthesizing dropper.wav ...",
        "transcribing dropper.wav ...",
        "eval summary: 2 samples: 2 processed, 0 cached, 0 partial",
        "main: avg synthesis 0.000s, avg transcribe 0.000s (n=2)",
    ]

    # Both sidecars present -> zero none-lines (found-lines instead).
    _write_sidecar(tmp_path / "corpus" / "chipcoach.yaml", {"voice": "chipcoach"})
    _write_sidecar(tmp_path / "corpus" / "dropper.yaml", {"voice": "dropper"})
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()

    err_lines = captured.err.splitlines()
    assert not any(ln.startswith("sidecar: none for ") for ln in err_lines)
    assert sum(ln.startswith("sidecar: found ") for ln in err_lines) == 2


# ---------------------------------------------------------------------------
# T6 — fingerprint v3 (fp_main + per-passage fps) + validation resume seam
# ---------------------------------------------------------------------------


def test_fingerprint_v3_payload_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    """fp_main is level- and passage-independent; per-passage fps differ."""
    from pocket_tts_stream.eval_harness.corpus import CLARA_PASSAGE, HARD_STRESS_PASSAGE

    base = runner.compute_eval_fingerprint(REF, LANGUAGE, "small", "faster-whisper")
    assert re.fullmatch(r"[0-9a-f]{64}", base)

    # The level does NOT enter fp_main: identical hex at every level's
    # would-be inputs (the parameter no longer exists).
    assert base == runner.compute_eval_fingerprint(REF, LANGUAGE, "small", "faster-whisper")

    # The passages do NOT enter fp_main either: editing the module constants
    # leaves fp_main untouched.
    assert runner.CLARA_PASSAGE == CLARA_PASSAGE
    assert runner.HARD_STRESS_PASSAGE == HARD_STRESS_PASSAGE
    monkeypatch.setattr(runner, "CLARA_PASSAGE", "CLARA-edited")
    assert runner.compute_eval_fingerprint(REF, LANGUAGE, "small", "faster-whisper") == base
    monkeypatch.setattr(runner, "CLARA_PASSAGE", CLARA_PASSAGE)
    monkeypatch.setattr(runner, "HARD_STRESS_PASSAGE", "HARD-edited")
    assert runner.compute_eval_fingerprint(REF, LANGUAGE, "small", "faster-whisper") == base

    # Per-passage fps: one distinct hex per passage, both different from
    # fp_main, each reacting to its own passage text.
    clara_fp = runner.compute_passage_fingerprint(
        REF, LANGUAGE, "small", "faster-whisper", "clara", CLARA_PASSAGE
    )
    stress_fp = runner.compute_passage_fingerprint(
        REF, LANGUAGE, "small", "faster-whisper", "hard-stress", HARD_STRESS_PASSAGE
    )
    assert re.fullmatch(r"[0-9a-f]{64}", clara_fp)
    assert len({base, clara_fp, stress_fp}) == 3
    assert (
        runner.compute_passage_fingerprint(
            REF, LANGUAGE, "small", "faster-whisper", "clara", "CLARA-edited"
        )
        != clara_fp
    )
    assert (
        runner.compute_passage_fingerprint(
            REF, LANGUAGE, "small", "faster-whisper", "hard-stress", HARD_STRESS_PASSAGE
        )
        == stress_fp
    )

    # min_rating is selection, not scoring: never fingerprinted (T5 proof
    # stands — same inputs at any min_rating resume as cached).


def test_fingerprint_version_bumped_to_4() -> None:
    """The v4 bump is deliberate: version 4 in the payload, v3 logs miss once."""
    assert runner.EVAL_FINGERPRINT_VERSION == 4


def test_fingerprint_postproc_axis() -> None:
    """The --best-fast DSP chain changes the audio, so it enters the fingerprint."""
    from pocket_tts_stream.eval_harness.corpus import CLARA_PASSAGE

    plain = runner.compute_eval_fingerprint(REF, LANGUAGE, "small", "faster-whisper")
    dsp = runner.compute_eval_fingerprint(
        REF, LANGUAGE, "small", "faster-whisper", postproc=True
    )
    assert re.fullmatch(r"[0-9a-f]{64}", dsp)
    assert dsp != plain

    plain_clara = runner.compute_passage_fingerprint(
        REF, LANGUAGE, "small", "faster-whisper", "clara", CLARA_PASSAGE
    )
    dsp_clara = runner.compute_passage_fingerprint(
        REF, LANGUAGE, "small", "faster-whisper", "clara", CLARA_PASSAGE, postproc=True
    )
    assert dsp_clara != plain_clara


def _validation_section(passage_id: str, fingerprint: str) -> list[str]:
    """One well-formed ``validation:`` section body (the writer's shape).

    ``fingerprint`` may be ``""`` to render the v2-era absent-bullet shape.
    """
    text = {"clara": runner.CLARA_PASSAGE, "hard-stress": runner.HARD_STRESS_PASSAGE}[passage_id]
    lines = [
        f"  - passage: {passage_id}",
        f"    reference: {text}",
        "    wer: 0.0% (S0 D0 I0 of N1)",
        "    cer: 0.0%",
        "    verdict: PASS",
        "    transcript: spoken words",
        "    dropped: 0",
        "    confirm:",
        "      - <none>",
        "    notes:",
    ]
    if fingerprint:
        lines.insert(1, f"    fingerprint: {fingerprint}")
    return lines


def _decide(log: Path, level: int) -> list[str]:
    """The T3 decider with the module's fixed passages and test inputs."""
    return runner.validation_resume_hit(
        log, level, ("clara", "hard-stress"), REF, LANGUAGE, "small", "faster-whisper"
    )


def test_validation_resume_hit_levels(tmp_path: Path) -> None:
    """Per-passage freshness: level semantics + per-passage fp gating.

    T3 semantics: the decider returns the MISSING passage ids (empty list =
    full hit); a passage is present only when its section exists AND its
    ``fingerprint:`` bullet matches the current per-passage fp.
    """
    clara_fp = runner.compute_passage_fingerprint(
        REF, LANGUAGE, "small", "faster-whisper", "clara", runner.CLARA_PASSAGE
    )
    stress_fp = runner.compute_passage_fingerprint(
        REF, LANGUAGE, "small", "faster-whisper", "hard-stress", runner.HARD_STRESS_PASSAGE
    )

    # Level 0: no validation sections required — main-only resume unchanged.
    log = tmp_path / "alba.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("sample: alba.wav\nverdict: PASS\n", encoding="utf-8")
    assert _decide(log, 0) == []
    # Level >= 1 with NO validation section on disk: every passage missing.
    assert _decide(log, 1) == ["clara"]
    assert _decide(log, 2) == ["clara", "hard-stress"]

    # A fresh clara section satisfies level 1 but not level 2.
    with_clara = tmp_path / "clara.log"
    with_clara.write_text(
        "sample: alba.wav\n"
        "validation:\n"
        + "\n".join(_validation_section("clara", clara_fp))
        + "\noverall_wer: 0.0%\n",
        encoding="utf-8",
    )
    assert _decide(with_clara, 1) == []
    assert _decide(with_clara, 2) == ["hard-stress"]

    # Both fresh sections satisfy level 2 — and an L2 log at L1 finds
    # nothing missing (the promotion-to-full-hit case, plan T3).
    with_both = tmp_path / "both.log"
    with_both.write_text(
        "sample: alba.wav\n"
        "validation:\n"
        + "\n".join(_validation_section("clara", clara_fp))
        + "\n"
        + "\n".join(_validation_section("hard-stress", stress_fp))
        + "\noverall_wer: 0.0%\n",
        encoding="utf-8",
    )
    assert _decide(with_both, 2) == []
    assert _decide(with_both, 1) == []

    # A STALE clara fp (passage text changed since the log was written):
    # that passage is missing again, the untouched one stays present.
    stale_clara = tmp_path / "stale.log"
    stale_clara.write_text(
        "sample: alba.wav\n"
        "validation:\n"
        + "\n".join(_validation_section("clara", "f" * 64))
        + "\n"
        + "\n".join(_validation_section("hard-stress", stress_fp))
        + "\noverall_wer: 0.0%\n",
        encoding="utf-8",
    )
    assert _decide(stale_clara, 2) == ["clara"]

    # An absent/empty fp bullet (v2-era or hand-written log): missing.
    no_fp = tmp_path / "nofp.log"
    no_fp.write_text(
        "sample: alba.wav\n"
        "validation:\n" + "\n".join(_validation_section("clara", "")) + "\noverall_wer: 0.0%\n",
        encoding="utf-8",
    )
    assert _decide(no_fp, 1) == ["clara"]


def test_validation_resume_hit_tolerant(tmp_path: Path) -> None:
    """Corrupt/absent validation state degrades to per-passage misses."""
    # Missing file: every required passage missing.
    assert _decide(tmp_path / "nope.log", 1) == ["clara"]
    assert _decide(tmp_path / "nope.log", 2) == ["clara", "hard-stress"]

    # Corrupt section (binary junk inside validation:): miss, no crash.
    # Binary junk makes the whole log unreadable as UTF-8 -> parser None.
    corrupt = tmp_path / "corrupt.log"
    corrupt.write_bytes(b"sample: alba.wav\nvalidation:\n  - \xff\xfe broken \x00\n")
    assert _decide(corrupt, 2) == ["clara", "hard-stress"]

    # A section header with no bullets at all: miss.
    empty = tmp_path / "empty.log"
    empty.write_text("sample: alba.wav\nvalidation:\nnotes: hi\n", encoding="utf-8")
    assert _decide(empty, 1) == ["clara"]

    # A truncated write (section never terminated): miss, never a crash.
    truncated = tmp_path / "truncated.log"
    truncated.write_text(
        "sample: alba.wav\nvalidation:\n  - passage: clara\n    fingerprint: " + "a" * 64 + "\n",
        encoding="utf-8",
    )
    assert _decide(truncated, 1) == ["clara"]


def test_old_fingerprint_log_misses_once(tmp_path, monkeypatch, capsys) -> None:
    """A v1-fingerprint log presented at v2 code re-synthesizes exactly once."""
    out, calls, transcriber, samples = _resume_setup(tmp_path, monkeypatch)
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    capsys.readouterr()
    assert len(calls) == 3

    # Hand-rewrite both logs' fingerprints to the v1 payload (version: 1,
    # no validation keys) — simulating logs written by pre-T6 code.
    v1_payload = {
        "reference_text": RESUME_REF,
        "language": LANGUAGE,
        "model_size": "small",
        "transcriber_name": "faster-whisper",
        "eval_seed": runner.EVAL_SEED,
        "confirm_seeds": list(runner.CONFIRM_SEEDS),
        "version": 1,
    }
    import hashlib
    import json

    v1_fp = hashlib.sha256(
        json.dumps(v1_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    for name in RESUME_NAMES:
        log = out / f"{name.removesuffix('.wav')}.log"
        log.write_text(
            re.sub(
                r"^fingerprint: [0-9a-f]{64}$",
                f"fingerprint: {v1_fp}",
                log.read_text(),
                flags=re.MULTILINE,
            ),
            encoding="utf-8",
        )

    # First v2 run: fingerprint mismatch -> everything re-processes.
    results = runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()
    assert len(calls) == 6  # both seed-0 synths + the confirm seed again
    assert "skipped (cached)" not in captured.err
    assert [r.name for r in results] == ["chipcoach.wav", "dropper.wav"]

    # Second v2 run: the rewritten v2 logs resume normally (missed once).
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()
    assert len(calls) == 6
    assert captured.err.count("skipped (cached)") == 2


def test_v2_fingerprint_log_misses_once(tmp_path, monkeypatch, capsys) -> None:
    """A v2-fingerprint log presented at v3 code re-synthesizes exactly once."""
    out, calls, transcriber, samples = _resume_setup(tmp_path, monkeypatch)
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    capsys.readouterr()
    assert len(calls) == 3

    # Hand-rewrite both logs' fingerprints to the v2 payload (version: 2,
    # validation_level + both passages) — simulating logs written by
    # pre-T2 code.
    v2_payload = {
        "reference_text": RESUME_REF,
        "language": LANGUAGE,
        "model_size": "small",
        "transcriber_name": "faster-whisper",
        "eval_seed": runner.EVAL_SEED,
        "confirm_seeds": list(runner.CONFIRM_SEEDS),
        "validation_level": 0,
        "clara_passage": runner.CLARA_PASSAGE,
        "hard_stress_passage": runner.HARD_STRESS_PASSAGE,
        "version": 2,
    }
    import hashlib
    import json

    v2_fp = hashlib.sha256(
        json.dumps(v2_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    for name in RESUME_NAMES:
        log = out / f"{name.removesuffix('.wav')}.log"
        log.write_text(
            re.sub(
                r"^fingerprint: [0-9a-f]{64}$",
                f"fingerprint: {v2_fp}",
                log.read_text(),
                flags=re.MULTILINE,
            ),
            encoding="utf-8",
        )

    # First v3 run: fingerprint mismatch -> everything re-processes.
    results = runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()
    assert len(calls) == 6  # both seed-0 synths + the confirm seed again
    assert "skipped (cached)" not in captured.err
    assert [r.name for r in results] == ["chipcoach.wav", "dropper.wav"]

    # Second v3 run: the rewritten v3 logs resume normally (missed once).
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()
    assert len(calls) == 6
    assert captured.err.count("skipped (cached)") == 2


def test_level_change_revalidates_via_section_gate(tmp_path, monkeypatch, capsys) -> None:
    """A level-0 cached log reused at level 2 re-validates (sections absent).

    v3 semantics: the level no longer enters the fingerprint, so the main
    pass itself stays cached — but the validation resume gate still misses
    for a PASS main with no ``validation:`` sections, and only the
    validating sample re-processes. A WARN main never validated, so its
    main hit alone resumes.
    """
    out, calls, transcriber, samples = _resume_setup(tmp_path, monkeypatch)
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber, high_validation=0)
    capsys.readouterr()
    assert len(calls) == 3

    results = runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    # chipcoach's PASS main misses the section gate -> clara + hard-stress
    # re-run (main stays cached); dropper's WARN main hit alone resumes:
    # 2 new synths.
    assert len(calls) == 5
    assert captured.err.count("skipped (cached)") == 1
    assert captured.err.count("skipped (cached): dropper.wav") == 1
    assert [r.name for r in results] == ["chipcoach.wav", "dropper.wav"]
    # The rewritten log carries the level-independent fp_main.
    expected = runner.compute_eval_fingerprint(RESUME_REF, LANGUAGE, "small", "faster-whisper")
    assert f"fingerprint: {expected}\n" in (out / "chipcoach.log").read_text()


def test_same_level_twice_resumes_with_validation_sections(tmp_path, monkeypatch, capsys) -> None:
    """Same level twice: the writer's sections validate the todo-6 gate.

    Only samples whose validation actually ran (PASS/REVIEW main) need
    their ``validation:`` sections on the rerun; a WARN/FAIL main never
    validated, so its main hit alone resumes. Hand-stripping a PASS
    sample's group re-processes it (miss, never a crash).
    """
    out, calls, transcriber, samples = _resume_setup(tmp_path, monkeypatch)
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    # chipcoach (PASS main) validates: main + clara + hard-stress; dropper
    # (WARN main) confirms only: main + confirm seed. 3 + 2 = 5.
    assert len(calls) == 5
    chip_text = (out / "chipcoach.log").read_text(encoding="utf-8")
    assert "validation:\n  - passage: clara\n" in chip_text
    assert "  - passage: hard-stress\n" in chip_text
    assert "overall_verdict: PASS\n" in chip_text

    # Second run: chipcoach's sections validate the todo-6 gate -> cached;
    # dropper's WARN main never validated -> main hit alone resumes.
    results = runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    assert len(calls) == 5  # zero re-synthesis
    assert captured.err.count("skipped (cached)") == 2
    assert [r.name for r in results] == ["chipcoach.wav", "dropper.wav"]
    assert results[1].validated_from_cache is False  # never validated: main-only

    # Hand-strip chipcoach's validation group (the truncated-write shape):
    # the todo-6 gate misses -> chipcoach re-processes; dropper still resumes.
    chip_log = out / "chipcoach.log"
    chip_log.write_text(chip_text[: chip_text.index("validation:\n")], encoding="utf-8")
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    assert len(calls) == 7  # chipcoach clara + hard-stress only (main stays cached)
    assert captured.err.count("skipped (cached)") == 1  # dropper only
    # The rewritten log self-heals: the sections are back.
    healed = chip_log.read_text(encoding="utf-8")
    assert "validation:\n  - passage: clara\n" in healed
    assert "overall_verdict: PASS\n" in healed


def test_yaml_hit_gated_on_validation_sections(tmp_path, monkeypatch, capsys) -> None:
    """A matching sidecar qa block must not bypass the validation gate.

    Regression (T6 wiring hole): the yaml-only fallback consulted
    ``_yaml_hit`` ungated, so a sidecar inscribed by the first run
    re-cached the sample forever without its ``validation:`` sections.
    Todo 8's writer makes fresh logs carry the sections, so the gate is
    exercised by hand-stripping them: the sidecar still matches, but both
    the log path and the gated yaml fallback must miss.
    """
    out, calls, _, samples = _resume_setup(tmp_path, monkeypatch)
    # Sidecar placement keeps the synth WAV next to the input as
    # ``<stem>-pocket_tts.wav`` (T4), so the canned transcriber keys on
    # those stems (the confirm seed becomes ``<stem>-pocket_tts.confirm-seed1``).
    transcriber = FakeTranscriber(
        {
            "chipcoach-pocket_tts": CHIPCOACH_TEXT,
            "dropper-pocket_tts": DROPPER_TEXT,
            "dropper-pocket_tts.confirm-seed1": RESUME_REF,
        }
    )
    for name in RESUME_NAMES:
        _write_sidecar(
            tmp_path / "corpus" / f"{name.removesuffix('.wav')}.yaml", {"user_rating": 5}
        )
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    # chipcoach (PASS main) validates: main + clara + hard-stress; dropper
    # (WARN main) confirms only: main + confirm seed. 3 + 2 = 5.
    assert len(calls) == 5

    # Hand-strip the validation groups todo 8's writer added (the
    # interrupted-before-validation-write shape): chipcoach's main
    # fingerprints and inscribed sidecar match, but its sections are gone —
    # so BOTH the log path and the gated yaml fallback must miss: partial
    # re-process (main stays cached). dropper's WARN main never validated,
    # so its main hit alone resumes regardless.
    for name in RESUME_NAMES:
        log = out / f"{name.removesuffix('.wav')}.log"
        text = log.read_text(encoding="utf-8")
        if "validation:\n" in text:
            log.write_text(text[: text.index("validation:\n")], encoding="utf-8")
    results = runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    assert len(calls) == 7  # chipcoach clara + hard-stress re-ran (main stays cached)
    assert captured.err.count("skipped (cached)") == 1
    assert captured.err.count("skipped (cached): dropper.wav") == 1
    assert [r.name for r in results] == ["chipcoach.wav", "dropper.wav"]

    # After the re-process, chipcoach's log self-heals (sections back) —
    # the next rerun skips both (dropper's main hit alone suffices).
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    assert len(calls) == 7  # zero re-synthesis: the self-healed log resumes
    assert captured.err.count("skipped (cached)") == 2


def test_warn_main_resumes_on_main_hit_alone(tmp_path, monkeypatch, capsys) -> None:
    """Level >= 1: a WARN main never validated, so its main hit alone skips."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "dropper.wav")
    calls = _stub_synth(monkeypatch)
    transcriber = FakeTranscriber({"dropper": DROPPER_TEXT, "dropper.confirm-seed1": RESUME_REF})
    sample = corpus / "dropper.wav"

    runner.run_eval([sample], RESUME_REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    assert len(calls) == 2  # main + confirm seed; no validation passages ran
    assert "validation:\n" not in (out / "dropper.log").read_text(encoding="utf-8")

    results = runner.run_eval([sample], RESUME_REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    assert len(calls) == 2  # main hit alone resumed: zero re-synthesis
    assert _live_lines(captured.err) == [
        "sidecar: none for dropper.wav (qa results not inscribed)",
        "skipped (cached): dropper.wav",
        "eval plan: 1 samples: 0 to-run, 1 full-cached, 0 partial-cached",
        # A WARN main never validated: neither bucket counts it.
        "validation L1: clara — 0 cached, 0 to-run",
        "validation L2: hard-stress — 0 cached, 0 to-run",
        "eval summary: 1 samples: 0 processed, 1 cached, 0 partial",
    ]
    (result,) = results
    assert result.validated_from_cache is False  # nothing to hydrate: never validated
    assert result.verdict == "WARN"


# ---------------------------------------------------------------------------
# T10 — sidecar qa: additive validation merge + thread-2 re-inscription
# ---------------------------------------------------------------------------

# v3 (plan T2): the top-level qa fingerprint is the level-independent
# fp_main; each validation entry carries its own per-passage fp.
CLARA_FP = runner.compute_passage_fingerprint(
    RESUME_REF, LANGUAGE, "small", "faster-whisper", "clara", CLARA_PASSAGE
)
STRESS_FP = runner.compute_passage_fingerprint(
    RESUME_REF, LANGUAGE, "small", "faster-whisper", "hard-stress", HARD_STRESS_PASSAGE
)


def test_yaml_merge_validation_additive(tmp_path: Path) -> None:
    """The additive trio merges current-run-wins; unknown keys survive."""
    sidecar = tmp_path / "alba.yaml"
    _write_sidecar(
        sidecar,
        {
            "voice": "alba",
            "license": "CC0",
            "user_rating": 7,
            "qa": {
                "user_note": "keep me",
                "validation": [{"passage": "clara", "stale": "entry"}],
                "overall_wer": 0.9,
                "overall_cer": 0.9,
            },
        },
    )
    entry = {
        "passage": "clara",
        "wer": 0.02,
        "cer": 0.01,
        "eval_verdict": "PASS",
        "eval_counts": {"mispronounced": 0, "missing": 0, "extra": 0, "dropped": 0},
        "eval_fingerprint": "f" * 64,
    }
    yaml_sidecar.write_eval_yaml(
        sidecar, _payload(validation=[entry], overall_wer=0.1428, overall_cer=0.061)
    )
    data = yaml.safe_load(sidecar.read_text(encoding="utf-8"))

    # Unknown keys survive at BOTH levels (proven with the new keys in play).
    assert data["voice"] == "alba"
    assert data["license"] == "CC0"
    qa = data["qa"]
    assert qa["user_note"] == "keep me"
    # Current-run-wins: the stale validation/overall_* values are replaced.
    assert qa["validation"] == [entry]
    assert qa["overall_wer"] == 0.1428
    assert qa["overall_cer"] == 0.061
    # Main-pass keys keep their exact meaning: metrics stay main-only and
    # the rating still reads the MAIN raw WER (4 band downgrades the 7).
    assert qa["metrics"] == {"wer": 0.1428, "cer": 0.061}
    assert data["user_rating"] == 4


def test_yaml_main_only_always_emits_keys(tmp_path: Path) -> None:
    """_build_qa always emits the trio: empty validation + overall == main."""
    sidecar = tmp_path / "alba.yaml"
    _write_sidecar(sidecar, {"qa": {}})
    yaml_sidecar.write_eval_yaml(sidecar, _payload())
    qa = yaml.safe_load(sidecar.read_text(encoding="utf-8"))["qa"]

    assert qa["validation"] == []
    assert qa["overall_wer"] == qa["metrics"]["wer"] == 0.1428
    assert qa["overall_cer"] == qa["metrics"]["cer"] == 0.061


def test_yaml_write_corrupt_noop(tmp_path: Path, capsys) -> None:
    """Corrupt sidecar at merge time: one warning, file bytes untouched."""
    sidecar = tmp_path / "alba.yaml"
    original = "qa: [unclosed\n  broken: {"
    sidecar.write_text(original, encoding="utf-8")

    yaml_sidecar.write_eval_yaml(sidecar, _payload())
    captured = capsys.readouterr()

    warnings = [ln for ln in captured.err.splitlines() if "warning:" in ln]
    assert len(warnings) == 1 and warnings[0].startswith("warning: pocket-tts-eval yaml skipped")
    assert (
        hashlib.sha256(sidecar.read_bytes()).hexdigest()
        == hashlib.sha256(original.encode("utf-8")).hexdigest()
    )


def test_yaml_write_pyyaml_missing_noop(tmp_path, monkeypatch, capsys) -> None:
    """Missing pyyaml at merge time: one warning, file bytes untouched."""
    sidecar = tmp_path / "alba.yaml"
    original = "user_rating: 7\n"
    sidecar.write_text(original, encoding="utf-8")
    monkeypatch.setitem(sys.modules, "yaml", None)

    yaml_sidecar.write_eval_yaml(sidecar, _payload())
    captured = capsys.readouterr()

    warnings = [ln for ln in captured.err.splitlines() if "warning:" in ln]
    assert len(warnings) == 1 and warnings[0].startswith("warning: pocket-tts-eval yaml skipped")
    assert (
        hashlib.sha256(sidecar.read_bytes()).hexdigest()
        == hashlib.sha256(original.encode("utf-8")).hexdigest()
    )


def test_rating_ignores_validation_fail(tmp_path: Path) -> None:
    """A validation FAIL never lowers the rating beyond the main WER's band."""
    sidecar = tmp_path / "alba.yaml"
    _write_sidecar(sidecar, {"user_rating": 9, "qa": {}})
    entry = {
        "passage": "clara",
        "wer": 1.0,
        "cer": 1.0,
        "eval_verdict": "FAIL",
        "eval_counts": {"mispronounced": 0, "missing": 5, "extra": 0, "dropped": 0},
        "eval_fingerprint": "f" * 64,
    }
    # Main WER 0.048 (<= 0.10 band: untouched) with an overall FAIL fed by
    # validation — the rating must stay untouched even so.
    yaml_sidecar.write_eval_yaml(
        sidecar,
        _payload(
            wer=0.048,
            eval_verdict="PASS",
            wer_review=False,
            validation=[entry],
            overall_wer=1.0,
            overall_cer=1.0,
        ),
    )
    data = yaml.safe_load(sidecar.read_text(encoding="utf-8"))

    assert data["user_rating"] == 9
    assert data["qa"]["overall_wer"] == 1.0  # the FAIL is recorded...
    assert data["qa"]["validation"][0]["eval_verdict"] == "FAIL"
    # ...but never feeds the rating (still the main raw WER's band only).


# A level-2 fresh-run rig with a sidecar: chipcoach's PASS main validates
# and an empty clara transcript flips the worst-wins overall to FAIL while
# hard-stress stays an exact PASS. Clara's whole-sentence drop triggers her
# per-passage confirm (pinned clean, so the confirm outcome never taints
# the entry's FAIL-by-WER tier).
_LEVEL2_TEXTS = {
    "chipcoach-pocket_tts": CHIPCOACH_TEXT,
    "chipcoach-pocket_tts.clara": "",
    "chipcoach-pocket_tts.clara.confirm-seed1": CLARA_PASSAGE,
    "chipcoach-pocket_tts.hard-stress": HARD_STRESS_PASSAGE,
}


@pytest.mark.parametrize("thread", [1, 2])
def test_level2_sidecar_validation_qa(tmp_path, monkeypatch, capsys, thread) -> None:
    """Level-2 fresh run inscribes both passages with the run fingerprint."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "chipcoach.wav")
    calls = _stub_synth(monkeypatch)
    transcriber = FakeTranscriber(_LEVEL2_TEXTS)
    sidecar = corpus / "chipcoach.yaml"
    _write_sidecar(
        sidecar,
        {"voice": "chipcoach", "human_note": "keep me", "user_rating": 7, "qa": {"stale": True}},
    )
    sample = corpus / "chipcoach.wav"

    results = runner.run_eval(
        [sample], RESUME_REF, LANGUAGE, out, transcriber, high_validation=2, thread=thread
    )
    capsys.readouterr()

    assert len(calls) == 4  # main + clara + clara confirm seed + hard-stress
    result = results[0]
    assert result.verdict == "PASS"  # main verdict untouched
    assert result.final_verdict == "FAIL"  # clara's empty-transcript FAIL
    data = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    assert data["voice"] == "chipcoach" and data["human_note"] == "keep me"
    qa = data["qa"]
    assert qa["stale"] is True  # unknown qa sub-key preserved

    # The main fingerprints and the top-level qa fp are the level-independent
    # fp_main; each validation entry carries its own per-passage fp.
    log_text = (out / "chipcoach.log").read_text(encoding="utf-8")
    log_fp = re.search(r"^fingerprint: ([0-9a-f]{64})$", log_text, re.MULTILINE)
    assert log_fp is not None and log_fp.group(1) == FINGERPRINT
    assert qa["eval_fingerprint"] == FINGERPRINT
    clara, stress = qa["validation"]
    assert [clara["passage"], stress["passage"]] == ["clara", "hard-stress"]
    assert clara["wer"] == pytest.approx(1.0) and clara["cer"] == pytest.approx(1.0)
    assert clara["eval_verdict"] == "FAIL"  # the raw tier, unmapped
    assert clara["eval_counts"]["mispronounced"] == 0
    assert clara["eval_counts"]["missing"] == len(result.validation[0].score.missing)
    assert clara["eval_counts"]["extra"] == 0
    assert clara["eval_counts"]["dropped"] == len(result.validation[0].score.dropped_sentences)
    assert clara["eval_fingerprint"] == CLARA_FP
    assert stress["wer"] == 0.0 and stress["eval_verdict"] == "PASS"
    assert stress["eval_counts"] == {"mispronounced": 0, "missing": 0, "extra": 0, "dropped": 0}
    assert stress["eval_fingerprint"] == STRESS_FP

    # The log's validation sections carry the same per-passage fps.
    assert f"    fingerprint: {CLARA_FP}\n" in log_text
    assert f"    fingerprint: {STRESS_FP}\n" in log_text

    # overall_* are the raw maxima off the todo-7 properties; metrics stay
    # main-only.
    assert qa["overall_wer"] == pytest.approx(1.0)
    assert qa["overall_cer"] == pytest.approx(1.0)
    assert qa["metrics"]["wer"] == pytest.approx(result.score.wer)
    assert qa["metrics"]["wer"] < 0.15
    # user_rating still keys off the MAIN raw WER only: the 4.8% band
    # leaves the human's 7 untouched despite clara's FAIL.
    assert data["user_rating"] == 7


def test_thread2_sidecar_qa_matches_thread1(tmp_path, monkeypatch, capsys) -> None:
    """thread=2's validation-drain re-inscription equals thread=1's qa."""
    sidecars = []
    for thread in (1, 2):
        base = tmp_path / f"lane{thread}"
        _write_sample(base / "corpus" / "chipcoach.wav")
        calls = _stub_synth(monkeypatch)
        transcriber = FakeTranscriber(_LEVEL2_TEXTS)
        sidecar = base / "corpus" / "chipcoach.yaml"
        _write_sidecar(sidecar, {"voice": "chipcoach"})
        runner.run_eval(
            [base / "corpus" / "chipcoach.wav"],
            RESUME_REF,
            LANGUAGE,
            base / "eval",
            transcriber,
            high_validation=2,
            thread=thread,
        )
        capsys.readouterr()
        assert len(calls) == 4  # equal work in both lanes
        sidecars.append(sidecar)

    qa1 = yaml.safe_load(sidecars[0].read_text(encoding="utf-8"))["qa"]
    qa2 = yaml.safe_load(sidecars[1].read_text(encoding="utf-8"))["qa"]
    qa1.pop("analyzed_at")  # the only legitimate per-write difference
    qa2.pop("analyzed_at")
    # The lanes live in sibling directories: compare the kept-WAV by name.
    qa1["asr"]["audio"] = Path(qa1["asr"]["audio"]).name
    qa2["asr"]["audio"] = Path(qa2["asr"]["audio"]).name
    assert qa1 == qa2
    assert len(qa1["validation"]) == 2
    assert qa1["overall_wer"] == pytest.approx(1.0)


def test_skip_backfill_carries_validation(tmp_path, monkeypatch, capsys) -> None:
    """A log-hit backfill rebuilds qa WITH the hydrated validation entries."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "chipcoach.wav")
    _stub_synth(monkeypatch)
    transcriber = FakeTranscriber(_LEVEL2_TEXTS)
    sidecar = corpus / "chipcoach.yaml"
    _write_sidecar(sidecar, {"voice": "chipcoach", "human_note": "keep me"})
    sample = corpus / "chipcoach.wav"

    runner.run_eval([sample], RESUME_REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    assert yaml.safe_load(sidecar.read_text(encoding="utf-8"))["qa"]["validation"]

    # Interrupted-run shape: the level-2 log is current (sections intact)
    # but the sidecar's qa block is gone — the skip backfills from the log.
    _write_sidecar(sidecar, {"voice": "chipcoach", "human_note": "keep me"})

    results = runner.run_eval([sample], RESUME_REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    assert _live_lines(captured.err) == [
        f"sidecar: found {sidecar}",
        "skipped (cached): chipcoach.wav",
        "eval plan: 1 samples: 0 to-run, 1 full-cached, 0 partial-cached",
        "validation L1: clara — 1 cached, 0 to-run",
        "validation L2: hard-stress — 1 cached, 0 to-run",
        "eval summary: 1 samples: 0 processed, 1 cached, 0 partial",
    ]
    assert results[0].validated_from_cache is True
    data = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    assert data["human_note"] == "keep me"
    qa = data["qa"]
    # The hydrated records rebuild the same entries (1.0/0.0 percents are
    # exact at 1-decimal precision; main metrics pick up display rounding).
    assert [e["passage"] for e in qa["validation"]] == ["clara", "hard-stress"]
    assert qa["validation"][0]["wer"] == pytest.approx(1.0)
    assert qa["validation"][0]["eval_verdict"] == "FAIL"
    assert qa["validation"][1]["eval_verdict"] == "PASS"
    assert qa["overall_wer"] == pytest.approx(1.0)
    assert qa["overall_cer"] == pytest.approx(1.0)
    assert qa["eval_fingerprint"] == FINGERPRINT
    assert [e["eval_fingerprint"] for e in qa["validation"]] == [CLARA_FP, STRESS_FP]
    assert qa["metrics"]["wer"] == pytest.approx(0.048)


def test_corrupt_main_verdict_header_misses_in_folder_mode(tmp_path, monkeypatch, capsys) -> None:
    """A hand-edited off-tier main ``verdict:`` header is a miss, not a crash.

    F2 regression: the parsed main verdict flowed unvalidated into the
    cached-hit path, so ``_worst_verdict`` raised ``ValueError`` while
    rendering the folder-mode ranking table. The corrupt header must be a
    plain miss (re-process, never crash), like every other corrupt header.
    """
    out, calls, transcriber, samples = _resume_setup(tmp_path, monkeypatch)
    runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    capsys.readouterr()
    assert len(calls) == 3

    # Corrupt ONLY the main verdict line of one otherwise-valid cached log.
    log = out / "chipcoach.log"
    assert "verdict: PASS\n" in log.read_text(encoding="utf-8")
    log.write_text(
        log.read_text(encoding="utf-8").replace("verdict: PASS\n", "verdict: BOGUS\n", 1),
        encoding="utf-8",
    )

    # Folder mode: the ranking-table path that used to crash. The corrupt
    # sample re-processes (no skip line, no exception); the untouched
    # dropper log still resumes.
    results = runner.run_eval(samples, RESUME_REF, LANGUAGE, out, transcriber)
    captured = capsys.readouterr()

    assert len(calls) == 4  # chipcoach re-synthesized (main + confirm seed)
    assert "skipped (cached): chipcoach.wav" not in captured.err
    assert "skipped (cached): dropper.wav" in captured.err
    assert [r.name for r in results] == ["chipcoach.wav", "dropper.wav"]
