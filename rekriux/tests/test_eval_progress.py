"""T6 — tqdm bar lifecycle + ``progress`` callback threading (plan eval-progress-ux).

Fully offline: ``synthesize_for_sample`` is stubbed on the synthesize module
(the runner imports it lazily inside ``run_eval``) and the transcriber is the
canned ``FakeTranscriber`` from conftest — no model is ever loaded. The bar
is asserted through its OBJECT state (``bar.n`` / ``bar.total``) captured via
a ``_progress_bar`` spy — never stderr glyphs (tqdm's ``\\r`` rendering fights
``capsys``) — plus one coarse stderr smoke assert that a bar ran. The
no-tqdm path blocks the import via ``sys.modules`` (a ``None`` entry makes
the import machinery raise ``ImportError``) and pins the ``_live``-only
fallback: same results, exit 0, no bar object ever built.
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeTranscriber

from pocket_tts_stream.eval_harness import runner, synthesize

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


def _bar_spy(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Capture the bar object ``run_eval`` builds (None when tqdm is blocked)."""
    bars: list[Any] = []
    real = runner._progress_bar

    def spy(total: int):
        bar = real(total)
        bars.append(bar)
        return bar

    monkeypatch.setattr(runner, "_progress_bar", spy)
    return bars


def _no_bar_spy(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Record every ``_progress_bar`` call WITHOUT building a real bar."""
    calls: list[int] = []

    def spy(total: int):
        calls.append(total)

    monkeypatch.setattr(runner, "_progress_bar", spy)
    return calls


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
            f"{stem}-pocket_tts.clara": runner.CLARA_PASSAGE,
            f"{stem}-pocket_tts.hard-stress": runner.HARD_STRESS_PASSAGE,
        }
    )
    return out, corpus / name, calls, transcriber


def test_bar_total_and_n_fresh_run_with_validation(tmp_path, monkeypatch, capsys) -> None:
    """A fresh L2 run: total = 1 main + 2 dynamic validation units, n == total."""
    out, sample, calls, transcriber = _rig(tmp_path, monkeypatch)
    bars = _bar_spy(monkeypatch)

    results = runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    assert len(results) == 1
    assert len(calls) == 3  # main + clara + hard-stress
    (bar,) = bars
    assert bar is not None
    # Planning knows only the fresh main (1); the two validation passages
    # trigger off the PASS main verdict and grow the total dynamically.
    assert bar.total == 3
    assert bar.n == 3
    # Coarse stderr smoke assert: the bar rendered (tqdm writes to stderr).
    assert captured.err != ""


def test_bar_total_all_cached_is_no_bar(tmp_path, monkeypatch, capsys) -> None:
    """A fully-cached rerun plans zero units: no bar object is created."""
    out, sample, calls, transcriber = _rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    assert len(calls) == 3

    bars = _no_bar_spy(monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    assert len(calls) == 3  # zero re-synthesis
    assert bars == [0]  # zero planned units: the helper is called with 0 (disabled bar)
    assert "skipped (cached): alba.wav" in captured.err


def test_bar_total_partial_plan_counts_missing_passages(tmp_path, monkeypatch, capsys) -> None:
    """A partial plan's bar total counts ONLY the missing passages (2 at L0->L2)."""
    out, sample, calls, transcriber = _rig(tmp_path, monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=0)
    capsys.readouterr()
    assert len(calls) == 1

    bars = _bar_spy(monkeypatch)
    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()

    (bar,) = bars
    assert bar is not None
    assert bar.total == 2  # clara + hard-stress; the cached main never re-runs
    assert bar.n == 2
    assert len(calls) == 3


def test_bar_rating_skipped_only_is_no_bar(tmp_path, monkeypatch, capsys) -> None:
    """A rating gate that filters everything out plans zero units: no bar."""
    out, sample, _calls, transcriber = _rig(tmp_path, monkeypatch)
    sidecar = sample.with_suffix(".yaml")
    sidecar.write_text("user_rating: 1\n", encoding="utf-8")
    bars = _no_bar_spy(monkeypatch)

    results = runner.run_eval(
        [sample], REF, LANGUAGE, out, transcriber, high_validation=2, min_rating=6
    )
    captured = capsys.readouterr()

    assert results == []
    assert "skipped (rating): alba.wav" in captured.err
    assert bars == [0]  # zero planned units: the helper is called with 0 (disabled bar)


def test_bar_quiet_stdout_still_bare_score_line(tmp_path, monkeypatch, capsys) -> None:
    """``--quiet`` single-sample stdout stays the bare ``score:`` line."""
    out, sample, _calls, transcriber = _rig(tmp_path, monkeypatch)
    bars = _bar_spy(monkeypatch)

    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, quiet=True, high_validation=2)
    captured = capsys.readouterr()

    (bar,) = bars
    assert bar is not None and bar.n == 3  # the bar runs even with --quiet
    stdout_lines = [line for line in captured.out.splitlines() if line.strip()]
    assert len(stdout_lines) == 1
    assert stdout_lines[0].startswith("score:")


def test_no_tqdm_falls_back_to_live_lines(tmp_path, monkeypatch, capsys) -> None:
    """A blocked tqdm import: no bar, ``_live``-only stderr, exit 0, same results."""
    out, sample, calls, transcriber = _rig(tmp_path, monkeypatch)
    bars = _bar_spy(monkeypatch)
    monkeypatch.setitem(sys.modules, "tqdm", None)

    results = runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2)
    captured = capsys.readouterr()

    assert results and results[0].name == "alba.wav"
    assert len(calls) == 3
    assert bars == [None]  # _progress_bar returned None: no bar anywhere
    assert "synthesizing alba.wav ..." in captured.err
    assert "transcribing alba.wav ..." in captured.err


def test_bar_closed_on_synthesis_failure(tmp_path, monkeypatch, capsys) -> None:
    """A mid-run synthesis failure still closes the bar (try/finally)."""
    out, sample, _calls, transcriber = _rig(tmp_path, monkeypatch)

    def boom(*args, **kwargs):
        raise RuntimeError("synth exploded")

    monkeypatch.setattr(synthesize, "synthesize_for_sample", boom)
    bars = _bar_spy(monkeypatch)

    with pytest.raises(RuntimeError, match="synth exploded"):
        runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=0)

    (bar,) = bars
    assert bar is not None
    assert bar.disable is True  # tqdm marks a closed bar disabled


def test_bar_thread2_matches_thread1_totals(tmp_path, monkeypatch, capsys) -> None:
    """thread=2 ends at the same bar totals as thread=1 (monotonic, dynamic units)."""
    totals: list[tuple[int, int]] = []
    for thread in (1, 2):
        work = tmp_path / f"t{thread}"
        out, sample, calls, transcriber = _rig(work, monkeypatch)
        bars = _bar_spy(monkeypatch)
        runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=2, thread=thread)
        capsys.readouterr()
        assert len(calls) == 3
        (bar,) = bars
        assert bar is not None
        totals.append((bar.n, bar.total))
    assert totals[0] == totals[1] == (3, 3)


# ---------------------------------------------------------------------------
# T7 — pre-run + post-run stderr summaries (plan §5).
# ---------------------------------------------------------------------------


def _zero_score() -> runner.Score:
    return runner.Score(wer=0.0, cer=0.0, mispronounced=[], missing=[], extra=[], phrase_recall={})


def _record(passage: str, synthesis_s: float = 0.0, transcribe_s: float = 0.0):
    return runner.ValidationRecord(
        passage=passage,
        reference_text="",
        sample=Path("s.wav"),
        wav=Path("w.wav"),
        transcript="",
        score=_zero_score(),
        synthesis_s=synthesis_s,
        transcribe_s=transcribe_s,
    )


def _result(name: str, synthesis_s: float = 0.0, transcribe_s: float = 0.0, validation=()):
    return runner.SampleResult(
        sample=Path(f"{name}.wav"),
        name=name,
        log=Path(f"{name}.log"),
        wav=Path(f"{name}.wav"),
        transcript="",
        score=_zero_score(),
        language=LANGUAGE,
        seed=0,
        synthesis_s=synthesis_s,
        transcribe_s=transcribe_s,
        validation=list(validation),
    )


def _hit(result, verdict: str):
    result.verdict_override = verdict
    return runner._CachedHit(
        result=result,
        row=runner._ParsedRow(
            name=result.name,
            wer=0.0,
            cer=0.0,
            missed=0,
            dropped=0,
            verdict=verdict,
            main_wer=0.0,
            main_cer=0.0,
        ),
    )


def _planned(
    name: str, *, cached=None, partial_result=None, partial_missing=(), rating_skipped: bool = False
):
    return runner._Planned(
        sample=Path(f"{name}.wav"),
        name=name,
        wav=Path(f"{name}.wav"),
        log=Path(f"{name}.log"),
        source_sha256="a" * 64,
        cached=cached,
        partial_result=partial_result,
        partial_missing=list(partial_missing),
        rating_skipped=rating_skipped,
    )


def test_pre_summary_builder_levels_and_gate() -> None:
    """Exact golden lines for every level/gate combination of the builder."""
    fresh = _planned("fresh")
    partial = _planned(
        "partial",
        partial_result=_result("partial", validation=[_record("clara")]),
        partial_missing=["clara"],
    )
    cached_pass = _planned(
        "pass",
        cached=_hit(_result("pass", validation=[_record("clara"), _record("hard-stress")]), "PASS"),
    )
    cached_warn = _planned("warn", cached=_hit(_result("warn"), "WARN"))
    skipped = _planned("rated", rating_skipped=True)
    plans = [fresh, partial, cached_pass, cached_warn, skipped]

    # Level 2 + gate: totals, both level lines, the gate count.
    assert runner._pre_summary(plans, 2, 6) == [
        "eval plan: 5 samples: 1 to-run, 2 full-cached, 1 partial-cached, 1 rating-skipped",
        "validation L1: clara — 1 cached, 2 to-run",
        "validation L2: hard-stress — 2 cached, 1 to-run",
    ]
    # Level 1: only the L1 line.
    assert runner._pre_summary(plans, 1, None) == [
        "eval plan: 5 samples: 1 to-run, 2 full-cached, 1 partial-cached",
        "validation L1: clara — 1 cached, 2 to-run",
    ]
    # Level 0: no level lines; the rating-skipped count only when the gate
    # is set (always shown then, even at 0).
    assert runner._pre_summary([fresh], 0, None) == [
        "eval plan: 1 samples: 1 to-run, 0 full-cached, 0 partial-cached"
    ]
    assert runner._pre_summary([fresh], 0, 6) == [
        "eval plan: 1 samples: 1 to-run, 0 full-cached, 0 partial-cached, 0 rating-skipped"
    ]


def test_end_summary_builder_fresh_only_averaging() -> None:
    """Fresh-only averages: partial-bucket rule + cached exclusions, exact text.

    Adversarial timings: the cached sample's timings are NONZERO (the builder
    must exclude by plan kind, not by the zeroed-timings convention) and the
    partial's hydrated clara record is NONZERO (excluded by
    ``partial_missing``, not by value) — neither may pollute any average.
    """
    fresh = _planned("fresh")
    fresh_result = _result(
        "fresh", 1.0, 0.5, validation=[_record("clara", 2.0, 1.0), _record("hard-stress", 5.0, 2.0)]
    )
    partial_result = _result(
        "partial", validation=[_record("clara", 9.0, 9.0), _record("hard-stress", 3.0, 2.0)]
    )
    partial = _planned("partial", partial_result=partial_result, partial_missing=["hard-stress"])
    cached_hit = _hit(
        _result(
            "cached",
            9.0,
            9.0,
            validation=[_record("clara", 9.0, 9.0), _record("hard-stress", 9.0, 9.0)],
        ),
        "PASS",
    )
    cached = _planned("cached", cached=cached_hit)
    collected = [fresh_result, partial_result, cached_hit.result, None]
    plans = [fresh, partial, cached, _planned("rated", rating_skipped=True)]

    assert runner._end_summary(plans, collected, 6) == [
        "eval summary: 4 samples: 1 processed, 1 cached, 1 partial, 1 rating-skipped",
        "main: avg synthesis 1.000s, avg transcribe 0.500s (n=1)",
        "validation L1: clara — avg synthesis 2.000s, avg transcribe 1.000s (n=1)",
        "validation L2: hard-stress — avg synthesis 4.000s, avg transcribe 2.000s (n=2)",
    ]


def test_end_summary_builder_no_fresh_work() -> None:
    """All-cached (or empty) runs: totals line only, no average lines."""
    cached_hit = _hit(_result("cached"), "PASS")
    cached = _planned("cached", cached=cached_hit)
    assert runner._end_summary([cached], [cached_hit.result], None) == [
        "eval summary: 1 samples: 0 processed, 1 cached, 0 partial"
    ]


class _Clock:
    """Deterministic ``perf_counter`` stand-in: exactly 0.25 s per call."""

    def __init__(self) -> None:
        self._ticks = 0

    def perf_counter(self) -> float:
        value = self._ticks * 0.25
        self._ticks += 1
        return value


def _no_bar_spy_t7(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable the T6 bar so the stderr golden stays plain ``_live`` text."""
    monkeypatch.setattr(runner, "_progress_bar", lambda total: None)


def _mixed_rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Four-sample corpus for the mixed golden run (plan T7).

    All sidecar-bearing samples keep their WAVs next to the input (T4
    placement), so the canned transcriber keys on the ``-pocket_tts`` stems.
    """
    corpus = tmp_path / "corpus"
    out = tmp_path / "eval"
    names = ("alba", "beta", "gamma", "delta")
    for name in names:
        _write_sample(corpus / f"{name}.wav")
    for name in names[:3]:
        (corpus / f"{name}.yaml").write_text("user_rating: 7\n", encoding="utf-8")
    calls = _stub_synth(monkeypatch)
    texts: dict[str, str] = {}
    for name in names[:3]:
        stem = f"{name}-pocket_tts"
        texts[stem] = REF
        texts[f"{stem}.clara"] = runner.CLARA_PASSAGE
        texts[f"{stem}.hard-stress"] = runner.HARD_STRESS_PASSAGE
    samples = [corpus / f"{name}.wav" for name in names]
    return out, samples, calls, FakeTranscriber(texts), corpus


def test_mixed_run_golden_stderr_summaries(tmp_path, monkeypatch, capsys) -> None:
    """Golden stderr for a mixed run: fresh + partial + cached + rating-skipped.

    Seed runs cache beta at L0 (partial at L2) and gamma at L2 (full hit);
    alba runs fresh, delta is unrated (no sidecar) and rating-skipped. The
    clock is deterministic (0.25 s per ``perf_counter`` call: every fresh
    main measures 0.25/0.25, every fresh validation passage 0.75/0.25) and
    the bar is disabled (the no-tqdm fallback: plain ``_live`` text only).
    """
    out, samples, calls, transcriber, corpus = _mixed_rig(tmp_path, monkeypatch)
    runner.run_eval([samples[1]], REF, LANGUAGE, out, transcriber, high_validation=0)
    capsys.readouterr()
    runner.run_eval([samples[2]], REF, LANGUAGE, out, transcriber, high_validation=2)
    capsys.readouterr()
    assert len(calls) == 4  # beta main + gamma main + 2 passages

    _no_bar_spy_t7(monkeypatch)
    clock = _Clock()
    monkeypatch.setattr(runner, "time", clock)
    results = runner.run_eval(
        samples, REF, LANGUAGE, out, transcriber, high_validation=2, min_rating=6
    )
    captured = capsys.readouterr()

    assert len(calls) == 9  # alba main + 2 passages; beta's 2 missing passages
    assert [r.name for r in results] == ["alba.wav", "beta.wav", "gamma.wav"]
    expected_err = (
        f"sidecar: found {corpus / 'alba.yaml'}\n"
        f"sidecar: found {corpus / 'beta.yaml'}\n"
        f"sidecar: found {corpus / 'gamma.yaml'}\n"
        "skipped (cached): gamma.wav\n"
        "sidecar: none for delta.wav (qa results not inscribed)\n"
        "skipped (rating): delta.wav\n"
        "eval plan: 4 samples: 1 to-run, 1 full-cached, 1 partial-cached, 1 rating-skipped\n"
        "validation L1: clara — 1 cached, 2 to-run\n"
        "validation L2: hard-stress — 1 cached, 2 to-run\n"
        "synthesizing alba.wav ...\n"
        "transcribing alba.wav ...\n"
        "eval summary: 4 samples: 1 processed, 1 cached, 1 partial, 1 rating-skipped\n"
        "main: avg synthesis 0.250s, avg transcribe 0.250s (n=1)\n"
        "validation L1: clara — avg synthesis 0.750s, avg transcribe 0.250s (n=2)\n"
        "validation L2: hard-stress — avg synthesis 0.750s, avg transcribe 0.250s (n=2)\n"
    )
    assert captured.err == expected_err
    # stdout stays results-only: no summary text ever lands there.
    assert "eval plan" not in captured.out
    assert "eval summary" not in captured.out
    assert "=== alba.wav ===" in captured.out
    assert "rank  sample" in captured.out  # the table is stdout's last element


def test_level0_summaries_on_stderr_stdout_clean(tmp_path, monkeypatch, capsys) -> None:
    """Level 0 (the carve-out): summaries on stderr; stdout has none of them."""
    out, sample, _calls, transcriber = _rig(tmp_path, monkeypatch)
    _no_bar_spy_t7(monkeypatch)

    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, high_validation=0)
    captured = capsys.readouterr()

    assert "eval plan: 1 samples: 1 to-run, 0 full-cached, 0 partial-cached" in captured.err
    assert "eval summary: 1 samples: 1 processed, 0 cached, 0 partial" in captured.err
    assert "validation L1:" not in captured.err
    assert "eval plan:" not in captured.out
    assert "eval summary:" not in captured.out


def test_quiet_stdout_bare_score_stderr_summaries(tmp_path, monkeypatch, capsys) -> None:
    """``--quiet`` single-file stdout stays the bare ``score:`` line; the
    summaries still print on stderr (the §3 carve-out)."""
    out, sample, _calls, transcriber = _rig(tmp_path, monkeypatch)
    _no_bar_spy_t7(monkeypatch)

    runner.run_eval([sample], REF, LANGUAGE, out, transcriber, quiet=True, high_validation=2)
    captured = capsys.readouterr()

    stdout_lines = [line for line in captured.out.splitlines() if line.strip()]
    assert len(stdout_lines) == 1
    assert stdout_lines[0].startswith("score:")
    assert "eval plan:" in captured.err
    assert "eval summary:" in captured.err
