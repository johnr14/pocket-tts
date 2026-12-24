"""Todo 5 — ``run_eval(min_rating=...)``: the rating pre-filter at planning time.

Fully offline: ``synthesize_for_sample`` is stubbed on the synthesize module
(the runner imports it lazily inside ``run_eval``) and the transcriber is a
canned fake. The gate reads each sample's sidecar top-level ``user_rating``
BEFORE any resume decision, in sample order: unrated / under-rated samples
emit ``skipped (rating): <name>`` on stderr and are excluded from synthesis,
stdout blocks, and the ranking table with no writes to their files;
``min_rating=None`` (the default) is the zero-change off-path.
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import pytest
from conftest import FakeTranscriber

from pocket_tts_stream.eval_harness import runner, synthesize

REF = "I turn left and buy flour at the market."
LANG = "english_2026-04_24l"

NAMES = ("good.wav", "unrated.wav", "low.wav")


def _write_sample(path: Path) -> None:
    """A tiny valid 16-bit mono WAV (10 ms of silence)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x00\x00" * 240)


def _stub_synth(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Replace ``synthesize_for_sample`` with a tiny-WAV writer; log sample paths."""
    calls: list[Path] = []

    def fake(sample, text, language=LANG, seed=0, *, out_wav, warnings=None, chunk_stats=None):
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b"\x00\x00" * 240)
        calls.append(Path(sample))
        return out_wav

    monkeypatch.setattr(synthesize, "synthesize_for_sample", fake)
    return calls


def _rig(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sidecars: dict[str, str] | None = None,
    names=NAMES,
) -> tuple[Path, FakeTranscriber, list[Path], list[Path]]:
    """Write the corpus (+ optional raw sidecar YAML texts), stub, wire the fake."""
    corpus = tmp_path / "corpus"
    for name in names:
        _write_sample(corpus / name)
    for stem, text in (sidecars or {}).items():
        (corpus / f"{stem}.yaml").write_text(text, encoding="utf-8")
    calls = _stub_synth(monkeypatch)
    transcriber = FakeTranscriber(REF)  # every transcript matches REF -> PASS
    out = tmp_path / "eval"
    return out, transcriber, calls, [corpus / name for name in names]


def _snapshot(paths: list[Path]) -> dict[str, tuple[bytes, int]]:
    """Bytes + mtime_ns per file, keyed by name (the no-write assertion)."""
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths}


def _rating_skip_lines(err: str) -> list[str]:
    return [line for line in err.splitlines() if line.startswith("skipped (rating):")]


def test_gate_selects_only_rated_samples(tmp_path, monkeypatch, capsys) -> None:
    """The plan's QA happy path: 1 rated-selected + 1 unrated + 1 under-rated."""
    out, transcriber, calls, samples = _rig(
        tmp_path, monkeypatch, sidecars={"good": "user_rating: 8\n", "low": "user_rating: 3\n"}
    )

    results = runner.run_eval(samples, REF, LANG, out, transcriber, min_rating=6)
    captured = capsys.readouterr()

    assert [r.name for r in results] == ["good.wav"]
    assert [c.name for c in calls] == ["good.wav"]  # exactly one synthesize call
    assert _rating_skip_lines(captured.err) == [
        "skipped (rating): unrated.wav",
        "skipped (rating): low.wav",
    ]
    stdout = captured.out
    assert "=== good.wav ===" in stdout
    assert "=== unrated.wav ===" not in stdout and "=== low.wav ===" not in stdout
    table = stdout[stdout.index("rank  sample") :]
    assert "good.wav" in table
    assert "unrated.wav" not in table and "low.wav" not in table
    # No artifacts at all for the skipped samples (logs + audio WAVs absent).
    assert not (out / "unrated.log").exists()
    assert not (out / "low.log").exists()
    assert not (out / "audio" / "unrated.wav").exists()
    assert not (out / "audio" / "low.wav").exists()


def test_min_rating_none_disables_the_filter(tmp_path, monkeypatch, capsys) -> None:
    """Off-path (default): every sample processes, zero ``skipped (rating)`` lines."""
    out, transcriber, calls, samples = _rig(
        tmp_path, monkeypatch, sidecars={"good": "user_rating: 8\n", "low": "user_rating: 3\n"}
    )

    results = runner.run_eval(samples, REF, LANG, out, transcriber)
    captured = capsys.readouterr()

    assert [r.name for r in results] == list(NAMES)
    assert len(calls) == 3
    assert _rating_skip_lines(captured.err) == []
    table = captured.out[captured.out.index("rank  sample") :]
    for name in NAMES:
        assert name in table


@pytest.mark.parametrize(
    ("sidecar", "selected"),
    [
        ("user_rating: 6\n", True),  # rating == N is a SELECT (>= gate)
        ("user_rating: 5\n", False),  # rating < N is a SKIP
        ("user_rating: 0\n", False),
        ("user_rating: 10\n", True),
    ],
)
def test_gate_boundary_is_inclusive(tmp_path, monkeypatch, capsys, sidecar, selected) -> None:
    out, transcriber, calls, _ = _rig(
        tmp_path, monkeypatch, names=("solo.wav",), sidecars={"solo": sidecar}
    )
    sample = tmp_path / "corpus" / "solo.wav"

    results = runner.run_eval([sample], REF, LANG, out, transcriber, min_rating=6)

    assert (len(results) == 1) is selected
    assert len(calls) == (1 if selected else 0)


@pytest.mark.parametrize(
    "sidecar",
    [
        'user_rating: "8"\n',  # string
        "user_rating: 8.5\n",  # float
        "user_rating: true\n",  # bool True
        "user_rating: false\n",  # bool False
        "user_rating: null\n",  # explicit null
        "user_rating: [8]\n",  # non-scalar
        "qa:\n  eval_fingerprint: x\n",  # mapping without user_rating
        "- a\n- b\n",  # non-mapping root
        "user_rating: [unclosed\n",  # corrupt YAML
    ],
)
def test_tolerant_rating_reads_degrade_to_skip(tmp_path, monkeypatch, capsys, sidecar) -> None:
    """Any unreadable/ill-typed rating = unrated = SKIP, never a raise."""
    out, transcriber, calls, _ = _rig(
        tmp_path, monkeypatch, names=("odd.wav",), sidecars={"odd": sidecar}
    )
    sample = tmp_path / "corpus" / "odd.wav"

    results = runner.run_eval([sample], REF, LANG, out, transcriber, min_rating=6)
    captured = capsys.readouterr()

    assert results == []
    assert len(calls) == 0
    assert _rating_skip_lines(captured.err) == ["skipped (rating): odd.wav"]
    assert captured.out == ""


def test_missing_pyyaml_reads_as_unrated(tmp_path, monkeypatch, capsys) -> None:
    """A broken pyyaml install degrades to unrated (skip), never a raise."""
    monkeypatch.setitem(sys.modules, "yaml", None)
    out, transcriber, calls, _ = _rig(
        tmp_path, monkeypatch, names=("odd.wav",), sidecars={"odd": "user_rating: 8\n"}
    )
    sample = tmp_path / "corpus" / "odd.wav"

    results = runner.run_eval([sample], REF, LANG, out, transcriber, min_rating=6)
    captured = capsys.readouterr()

    assert results == []
    assert len(calls) == 0
    assert _rating_skip_lines(captured.err) == ["skipped (rating): odd.wav"]


def test_missing_sidecar_reads_as_unrated(tmp_path, monkeypatch, capsys) -> None:
    out, transcriber, calls, _ = _rig(tmp_path, monkeypatch, names=("bare.wav",))
    sample = tmp_path / "corpus" / "bare.wav"

    results = runner.run_eval([sample], REF, LANG, out, transcriber, min_rating=6)
    captured = capsys.readouterr()

    assert results == []
    assert len(calls) == 0
    assert _rating_skip_lines(captured.err) == ["skipped (rating): bare.wav"]


def test_corrupt_sidecar_is_skipped_and_left_untouched(tmp_path, monkeypatch, capsys) -> None:
    """A corrupt sidecar under the gate: skipped, bytes + mtime unchanged."""
    out, transcriber, _, _ = _rig(
        tmp_path, monkeypatch, names=("odd.wav",), sidecars={"odd": "user_rating: [unclosed\n"}
    )
    sample = tmp_path / "corpus" / "odd.wav"
    sidecar = sample.with_suffix(".yaml")
    before = _snapshot([sidecar])

    runner.run_eval([sample], REF, LANG, out, transcriber, min_rating=6)

    for name, (data, mtime) in _snapshot([sidecar]).items():
        got_bytes, got_mtime = before[name]
        assert data == got_bytes and mtime == got_mtime


def test_gate_runs_before_the_resume_decision(tmp_path, monkeypatch, capsys) -> None:
    """A valid cached log cannot rescue an under-rated sample: gate wins."""
    out, transcriber, calls, _ = _rig(
        tmp_path, monkeypatch, names=("solo.wav",), sidecars={"solo": "user_rating: 3\n"}
    )
    sample = tmp_path / "corpus" / "solo.wav"
    runner.run_eval([sample], REF, LANG, out, transcriber)  # populates the log

    runner.run_eval([sample], REF, LANG, out, transcriber, min_rating=6)
    err = capsys.readouterr().err

    assert _rating_skip_lines(err) == ["skipped (rating): solo.wav"]
    assert "skipped (cached): solo.wav" not in err
    assert len(calls) == 1  # no re-synthesis


def test_force_reprocesses_selected_but_respects_the_gate(tmp_path, monkeypatch, capsys) -> None:
    """--force reprocesses SELECTED samples only; unrated/under-rated stay skipped."""
    out, transcriber, calls, samples = _rig(
        tmp_path, monkeypatch, sidecars={"good": "user_rating: 8\n", "low": "user_rating: 3\n"}
    )
    runner.run_eval(samples, REF, LANG, out, transcriber)
    assert len(calls) == 3
    low_log = out / "low.log"
    unrated_log = out / "unrated.log"
    before = _snapshot([low_log, unrated_log])

    results = runner.run_eval(samples, REF, LANG, out, transcriber, force=True, min_rating=6)
    captured = capsys.readouterr()

    assert [r.name for r in results] == ["good.wav"]
    assert [c.name for c in calls] == ["good.wav", "unrated.wav", "low.wav", "good.wav"]
    assert _rating_skip_lines(captured.err) == [
        "skipped (rating): unrated.wav",
        "skipped (rating): low.wav",
    ]
    for name, (data, mtime) in _snapshot([low_log, unrated_log]).items():
        got_bytes, got_mtime = before[name]
        assert data == got_bytes and mtime == got_mtime, name


def test_skipped_samples_files_are_never_written(tmp_path, monkeypatch, capsys) -> None:
    """A filtered re-run touches nothing: logs, WAVs, and sidecars stay identical."""
    out, transcriber, _, samples = _rig(
        tmp_path, monkeypatch, sidecars={"good": "user_rating: 8\n", "low": "user_rating: 3\n"}
    )
    runner.run_eval(samples, REF, LANG, out, transcriber)  # fresh pass writes everything
    corpus = tmp_path / "corpus"
    watched = [
        out / "good.log",
        out / "unrated.log",
        out / "low.log",
        out / "audio" / "unrated.wav",  # no sidecar -> <outdir>/audio/ layout
        corpus / "good-pocket_tts.wav",  # sidecar-bearing -> kept next to the input
        corpus / "low-pocket_tts.wav",
        corpus / "good.yaml",
        corpus / "low.yaml",
    ]
    before = _snapshot(watched)

    results = runner.run_eval(samples, REF, LANG, out, transcriber, min_rating=6)
    captured = capsys.readouterr()

    assert [r.name for r in results] == ["good.wav"]  # resume hit, not re-processed
    assert "skipped (cached): good.wav" in captured.err
    for name, (data, mtime) in _snapshot(watched).items():
        got_bytes, got_mtime = before[name]
        assert data == got_bytes and mtime == got_mtime, name


def test_all_skipped_folder_is_an_empty_table_and_clean_exit(tmp_path, monkeypatch, capsys) -> None:
    out, transcriber, calls, samples = _rig(tmp_path, monkeypatch, names=("a.wav", "b.wav"))

    results = runner.run_eval(samples, REF, LANG, out, transcriber, min_rating=6)
    captured = capsys.readouterr()

    assert results == []
    assert len(calls) == 0
    assert _rating_skip_lines(captured.err) == [
        "skipped (rating): a.wav",
        "skipped (rating): b.wav",
    ]
    assert "rank  sample" in captured.out  # the empty table shell still renders
    assert ".wav" not in captured.out[captured.out.index("rank  sample") :]


def test_single_skipped_sample_prints_no_stdout(tmp_path, monkeypatch, capsys) -> None:
    out, transcriber, calls, _ = _rig(tmp_path, monkeypatch, names=("bare.wav",))
    sample = tmp_path / "corpus" / "bare.wav"

    for quiet in (False, True):
        results = runner.run_eval([sample], REF, LANG, out, transcriber, quiet=quiet, min_rating=6)
        assert results == []
        assert capsys.readouterr().out == ""
    assert len(calls) == 0


def test_min_rating_is_not_a_fingerprint_input(tmp_path, monkeypatch, capsys) -> None:
    """Turning the gate on must not invalidate cached logs (selection, not scoring)."""
    out, transcriber, calls, samples = _rig(
        tmp_path,
        monkeypatch,
        names=("a.wav", "b.wav"),
        sidecars={"a": "user_rating: 8\n", "b": "user_rating: 8\n"},
    )
    runner.run_eval(samples, REF, LANG, out, transcriber)
    assert len(calls) == 2

    results = runner.run_eval(samples, REF, LANG, out, transcriber, min_rating=6)
    captured = capsys.readouterr()

    assert [r.name for r in results] == ["a.wav", "b.wav"]
    assert captured.err.count("skipped (cached):") == 2
    assert _rating_skip_lines(captured.err) == []
    assert len(calls) == 2  # resume fingerprints still match


def test_rating_gate_works_through_the_pipelined_lane(tmp_path, monkeypatch, capsys) -> None:
    """thread=2: skipped slots stay None, no synthesis, stdout matches the filter."""
    out, transcriber, calls, samples = _rig(
        tmp_path, monkeypatch, sidecars={"good": "user_rating: 8\n", "low": "user_rating: 3\n"}
    )

    results = runner.run_eval(samples, REF, LANG, out, transcriber, thread=2, min_rating=6)
    captured = capsys.readouterr()

    assert [r.name for r in results] == ["good.wav"]
    assert [c.name for c in calls] == ["good.wav"]
    assert _rating_skip_lines(captured.err) == [
        "skipped (rating): unrated.wav",
        "skipped (rating): low.wav",
    ]
    stdout = captured.out
    assert "=== unrated.wav ===" not in stdout and "=== low.wav ===" not in stdout
    table = stdout[stdout.index("rank  sample") :]
    assert "good.wav" in table
    assert "unrated.wav" not in table and "low.wav" not in table
    assert not (out / "unrated.log").exists() and not (out / "low.log").exists()
