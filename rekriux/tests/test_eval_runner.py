"""Todo 6 — ``eval_harness.runner``: console UX + per-sample ``.log`` artifacts.

Fully offline: the transcriber is a canned-text fake and
``synthesize_for_sample`` is stubbed on the synthesize module (the runner
imports it lazily inside ``run_eval``, so the patch is picked up at call
time). The byte-exact assertions pin the plan's console block, ranking
table and ``.log`` layout; the hand-computed WER/CER values come from the
processed strings recorded in the module comments below.
"""

from __future__ import annotations

import re
import wave
from pathlib import Path

import pytest
from conftest import FakeTranscriber

from pocket_tts_stream.eval_harness import runner, synthesize
from pocket_tts_stream.eval_harness.corpus import (
    CLARA_PASSAGE,
    DIAGNOSTIC_PHRASES,
    HARD_STRESS_PASSAGE,
)
from pocket_tts_stream.eval_harness.metrics import Score, process_text

# Reference passage and its processed form (the alignment input):
# "i turn left and buy flour at the market" -> 9 words (N9) / 39 chars.
REF = "I turn left and buy flour at the market."
# Hand-derived scores (jiwer over the processed strings above) + T5 verdict
# tiers (FAIL >= 15% or confirmed drop; WARN unconfirmed drop; REVIEW > 10%
# or keyword miss; else PASS):
#   alba:      identical text            -> WER 0.0%   CER 0.0%   PASS
#   chipcoach: "+ uh" tail               -> WER 1/9    CER 3/39   REVIEW (11.1% > 10%)
#   coach:     left->right (4 char ops)  -> WER 1/9    CER 4/39   REVIEW (keyword "left" miss)
#   gps:       keep "I turn left"        -> WER 6/9    CER 28/39  FAIL (66.7% >= 15%)
# chipcoach and coach tie on WER; CER (7.7% < 10.3%) breaks the tie.
TRANSCRIPTS = {
    "alba": "I turn left and buy flour at the market.",
    "chipcoach": "I turn left and buy flour at the market uh",
    "coach": "I turn right and buy flour at the market.",
    "gps": "I turn left",
}
SAMPLE_NAMES = ("alba.wav", "chipcoach.wav", "coach.wav", "gps.wav")

# The fingerprint is a pure function of the fingerprinted inputs (all fixed
# in this module's fixture), so one precomputed value pins all three logs.
FINGERPRINT = runner.compute_eval_fingerprint(REF, "english_2026-04_24l", "small", "faster-whisper")

EXPECTED_TABLE = (
    "rank  sample         WER     CER     missed  dropped  verdict\n"
    "----  -------------  ------  ------  ------  -------  -------\n"
    "1     alba.wav       0.0%    0.0%    0       0        PASS\n"
    "2     chipcoach.wav  11.1%   7.7%    0       0        REVIEW\n"
    "3     coach.wav      11.1%   10.3%   0       0        REVIEW\n"
    "4     gps.wav        66.7%   71.8%   6       0        FAIL\n"
)

# The phrase-recall truth for every transcript above: the registry's six
# phrases, probed against each processed transcript (todo 3: bouquet sits
# exactly where flower was).
EXPECTED_PHRASES_ALBA = 'phrase: "turn left" [HIT]  "rural" [MISS]  "Worcestershire" [MISS]  "flour" [HIT]  "bouquet" [MISS]  "sixth" [MISS]'
EXPECTED_PHRASES_GPS = 'phrase: "turn left" [HIT]  "rural" [MISS]  "Worcestershire" [MISS]  "flour" [MISS]  "bouquet" [MISS]  "sixth" [MISS]'


def _write_sample(path: Path) -> None:
    """A tiny valid 16-bit mono WAV (10 ms of silence)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x00\x00" * 240)


def _live_lines(err: str) -> list[str]:
    """stderr lines with tqdm bar frames stripped and timing averages masked.

    The T7 summaries share the stream; their wall-clock timing averages are
    masked to a fixed ``0.000s`` placeholder so the goldens stay exact."""
    masked = re.sub(r"avg (synthesis|transcribe) [0-9]+\.[0-9]+s", r"avg \1 0.000s", err)
    stripped = re.sub(r"\r[^\n\r]*?%[|#][^\n\r]*?\]", "", masked).splitlines()
    return [ln for ln in stripped if ln]  # bar close/refresh leaves stray empties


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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names=SAMPLE_NAMES
) -> tuple[Path, FakeTranscriber, list[tuple[str, str, Path, int]]]:
    """Write the fake corpus, stub synthesis, wire the canned transcriber."""
    out = tmp_path / "eval"
    for name in names:
        _write_sample(tmp_path / "corpus" / name)
    calls = _stub_synth(monkeypatch)
    transcriber = FakeTranscriber(
        {stem: TRANSCRIPTS[stem] for stem in (n.removesuffix(".wav") for n in names)}
    )
    return out, transcriber, calls


def _samples(corpus: Path, names=SAMPLE_NAMES) -> list[Path]:
    return [corpus / name for name in names]


def _normalize_timings(text: str) -> str:
    """Replace the wall-time values so byte-exact comparison stays deterministic."""
    text = re.sub(r"synthesis_s: [\d.]+", "synthesis_s: T", text)
    return re.sub(r"transcribe_s: [\d.]+", "transcribe_s: T", text)


def test_registry_pin() -> None:
    """The hardcoded phrase lines below pin the live registry (fixed order)."""
    assert DIAGNOSTIC_PHRASES == [
        "turn left",
        "rural",
        "Worcestershire",
        "flour",
        "bouquet",
        "sixth",
    ]


def test_log_is_byte_exact(tmp_path, monkeypatch) -> None:
    """<outdir>/<stem>.log: keys + order + values byte-exact (timings normalized)."""
    out, transcriber, calls = _setup(tmp_path, monkeypatch)
    samples = _samples(tmp_path / "corpus")
    runner.run_eval(samples, REF, "english_2026-04_24l", out, transcriber)

    sample_hashes = {
        stem: runner.sha256_file(tmp_path / "corpus" / f"{stem}.wav")
        for stem in ("coach", "chipcoach", "gps")
    }
    expected = {
        "coach": (
            f"sample: coach.wav\n"
            f"reference: {REF}\n"
            f"language: english_2026-04_24l\n"
            f"seed: 0\n"
            f"fingerprint: {FINGERPRINT}\n"
            f"source_sha256: {sample_hashes['coach']}\n"
            f"audio: {out / 'audio' / 'coach.wav'}\n"
            f"wer: 11.1% (S1 D0 I0 of N9)\n"
            f"cer: 10.3%\n"
            f"verdict: REVIEW\n"
            f"synthesis_s: T\n"
            f"transcribe_s: T\n"
            f"warnings_no_eos: 0\n"
            f"warnings_skipped_words: 0\n"
            f"transcript: I turn right and buy flour at the market.\n"
            f"mispronounced:\n"
            f'  - "left" -> "right" (ref word 3)\n'
            f"missing:\n"
            f"  - <none>\n"
            f"extra:\n"
            f"  - <none>\n"
            f"phrase_recall:\n"
            f'  - "turn left": MISS\n'
            f'  - "rural": MISS\n'
            f'  - "Worcestershire": MISS\n'
            f'  - "flour": HIT\n'
            f'  - "bouquet": MISS\n'
            f'  - "sixth": MISS\n'
            f"keyword_recall:\n"
            f'  - "left": MISS\n'
            f'  - "turn": HIT\n'
            f"dropped_sentences:\n"
            f"  - <none>\n"
            f"stutter:\n"
            f"  - <none>\n"
            f"chunks:\n"
            f"  - <none>\n"
            f"audio_health:\n"
            f"  - audio_s: 0.010\n"
            f"  - silence_frac: 1.000\n"
            f"  - clip_frac: 0.000\n"
            f"  - peak: 0.000\n"
            f"  - rms: 0.000\n"
            f"confirm:\n"
            f"  - <none>\n"
            f"notes:\n"
        ),
        "chipcoach": (
            f"sample: chipcoach.wav\n"
            f"reference: {REF}\n"
            f"language: english_2026-04_24l\n"
            f"seed: 0\n"
            f"fingerprint: {FINGERPRINT}\n"
            f"source_sha256: {sample_hashes['chipcoach']}\n"
            f"audio: {out / 'audio' / 'chipcoach.wav'}\n"
            f"wer: 11.1% (S0 D0 I1 of N9)\n"
            f"cer: 7.7%\n"
            f"verdict: REVIEW\n"
            f"synthesis_s: T\n"
            f"transcribe_s: T\n"
            f"warnings_no_eos: 0\n"
            f"warnings_skipped_words: 0\n"
            f"transcript: I turn left and buy flour at the market uh\n"
            f"mispronounced:\n"
            f"  - <none>\n"
            f"missing:\n"
            f"  - <none>\n"
            f"extra:\n"
            f'  - "uh" (hyp word 10)\n'
            f"phrase_recall:\n"
            f'  - "turn left": HIT\n'
            f'  - "rural": MISS\n'
            f'  - "Worcestershire": MISS\n'
            f'  - "flour": HIT\n'
            f'  - "bouquet": MISS\n'
            f'  - "sixth": MISS\n'
            f"keyword_recall:\n"
            f'  - "left": HIT\n'
            f'  - "turn": HIT\n'
            f"dropped_sentences:\n"
            f"  - <none>\n"
            f"stutter:\n"
            f"  - <none>\n"
            f"chunks:\n"
            f"  - <none>\n"
            f"audio_health:\n"
            f"  - audio_s: 0.010\n"
            f"  - silence_frac: 1.000\n"
            f"  - clip_frac: 0.000\n"
            f"  - peak: 0.000\n"
            f"  - rms: 0.000\n"
            f"confirm:\n"
            f"  - <none>\n"
            f"notes:\n"
        ),
        "gps": (
            f"sample: gps.wav\n"
            f"reference: {REF}\n"
            f"language: english_2026-04_24l\n"
            f"seed: 0\n"
            f"fingerprint: {FINGERPRINT}\n"
            f"source_sha256: {sample_hashes['gps']}\n"
            f"audio: {out / 'audio' / 'gps.wav'}\n"
            f"wer: 66.7% (S0 D6 I0 of N9)\n"
            f"cer: 71.8%\n"
            f"verdict: FAIL\n"
            f"synthesis_s: T\n"
            f"transcribe_s: T\n"
            f"warnings_no_eos: 0\n"
            f"warnings_skipped_words: 0\n"
            f"transcript: I turn left\n"
            f"mispronounced:\n"
            f"  - <none>\n"
            f"missing:\n"
            f'  - "and"\n'
            f'  - "buy"\n'
            f'  - "flour"\n'
            f'  - "at"\n'
            f'  - "the"\n'
            f'  - "market"\n'
            f"extra:\n"
            f"  - <none>\n"
            f"phrase_recall:\n"
            f'  - "turn left": HIT\n'
            f'  - "rural": MISS\n'
            f'  - "Worcestershire": MISS\n'
            f'  - "flour": MISS\n'
            f'  - "bouquet": MISS\n'
            f'  - "sixth": MISS\n'
            f"keyword_recall:\n"
            f'  - "left": HIT\n'
            f'  - "turn": HIT\n'
            f"dropped_sentences:\n"
            f"  - <none>\n"
            f"stutter:\n"
            f"  - <none>\n"
            f"chunks:\n"
            f"  - <none>\n"
            f"audio_health:\n"
            f"  - audio_s: 0.010\n"
            f"  - silence_frac: 1.000\n"
            f"  - clip_frac: 0.000\n"
            f"  - peak: 0.000\n"
            f"  - rms: 0.000\n"
            f"confirm:\n"
            f"  - <none>\n"
            f"notes:\n"
        ),
    }
    for stem, want in expected.items():
        log = out / f"{stem}.log"
        assert log.exists()
        got = log.read_bytes()
        assert b"\r" not in got  # LF-only, UTF-8
        assert _normalize_timings(got.decode("utf-8")) == want, stem

    # The synthesis seam: keyword-only out_wav lands in <outdir>/audio/, the
    # reference text and pinned seed flow through unchanged.
    assert [c[0] for c in calls] == [str(s) for s in samples]
    assert all(c[1] == REF and c[3] == 0 for c in calls)
    assert sorted(c[2] for c in calls) == sorted(
        out / "audio" / f"{Path(s).stem}.wav" for s in samples
    )
    # The transcriber seam: the produced WAV path + the runner's language.
    assert [(p.name, lang) for p, lang in transcriber.calls] == [
        (f"{Path(s).stem}.wav", "english_2026-04_24l") for s in samples
    ]


def test_terminal_block_byte_exact(tmp_path, monkeypatch, capsys) -> None:
    """Per-sample stdout block matches the plan exactly, streamed in order."""
    out, transcriber, _ = _setup(tmp_path, monkeypatch)
    samples = _samples(tmp_path / "corpus")
    runner.run_eval(samples, REF, "english_2026-04_24l", out, transcriber)
    stdout = capsys.readouterr().out

    alba_block = (
        f"=== alba.wav ===\n"
        f"score: WER 0.0% (S0 D0 I0)  CER 0.0%   verdict: PASS\n"
        f"{EXPECTED_PHRASES_ALBA}\n"
        f"mispronounced (0):\n"
        f"missing (0):\n"
        f"extra (0):\n"
        f"dropped (0):\n"
        f"confirm: not-run\n"
        f"log: {out / 'alba.log'}\n"
    )
    assert stdout.startswith(alba_block)

    gps_block = (
        f"=== gps.wav ===\n"
        f"score: WER 66.7% (S0 D6 I0)  CER 71.8%   verdict: FAIL\n"
        f"{EXPECTED_PHRASES_GPS}\n"
        f"mispronounced (0):\n"
        f"missing (6): "
        f'"and"  "buy"  "flour"  "at"  "the"  "market"\n'
        f"extra (0):\n"
        f"dropped (0):\n"
        f"confirm: not-run\n"
        f"log: {out / 'gps.log'}\n"
    )
    assert gps_block in stdout
    # Streamed: blocks in processing order, table last.
    positions = [stdout.index(f"=== {name} ===") for name in SAMPLE_NAMES]
    assert positions == sorted(positions)
    assert stdout.index("rank  sample") > positions[-1]


def test_ranking_table_byte_exact(tmp_path, monkeypatch, capsys) -> None:
    """The folder run ends with the plan's fixed-width table (WER asc, CER tie)."""
    out, transcriber, _ = _setup(tmp_path, monkeypatch)
    samples = _samples(tmp_path / "corpus")
    runner.run_eval(samples, REF, "english_2026-04_24l", out, transcriber)
    stdout = capsys.readouterr().out

    # One blank line separates the streamed blocks from the table.
    assert stdout.endswith("\n\n" + EXPECTED_TABLE)


def test_quiet_folder_prints_only_table(tmp_path, monkeypatch, capsys) -> None:
    out, transcriber, _ = _setup(tmp_path, monkeypatch)
    samples = _samples(tmp_path / "corpus")
    runner.run_eval(samples, REF, "english_2026-04_24l", out, transcriber, quiet=True)
    captured = capsys.readouterr()

    assert captured.out == EXPECTED_TABLE
    # Liveness stays on stderr in quiet mode (stdout is the only silenced stream).
    assert captured.err.count("synthesizing ") == 4


def test_quiet_single_prints_only_score_line(tmp_path, monkeypatch, capsys) -> None:
    out, transcriber, _ = _setup(tmp_path, monkeypatch, names=("alba.wav",))
    sample = tmp_path / "corpus" / "alba.wav"
    runner.run_eval([sample], REF, "english_2026-04_24l", out, transcriber, quiet=True)
    captured = capsys.readouterr()

    assert captured.out == ("score: WER 0.0% (S0 D0 I0)  CER 0.0%   verdict: PASS\n")


def test_single_file_non_quiet_prints_block_without_table(tmp_path, monkeypatch, capsys) -> None:
    out, transcriber, _ = _setup(tmp_path, monkeypatch, names=("alba.wav",))
    sample = tmp_path / "corpus" / "alba.wav"
    runner.run_eval([sample], REF, "english_2026-04_24l", out, transcriber)
    stdout = capsys.readouterr().out

    assert stdout.count("=== alba.wav ===") == 1
    assert "rank  sample" not in stdout  # no ranking table in single-file mode


def test_stderr_liveness_per_stage(tmp_path, monkeypatch, capsys) -> None:
    out, transcriber, _ = _setup(tmp_path, monkeypatch, names=("alba.wav", "gps.wav"))
    samples = _samples(tmp_path / "corpus", names=("alba.wav", "gps.wav"))
    runner.run_eval(samples, REF, "english_2026-04_24l", out, transcriber)
    err = capsys.readouterr().err

    assert _live_lines(err) == [
        "sidecar: none for alba.wav (qa results not inscribed)",
        "sidecar: none for gps.wav (qa results not inscribed)",
        "eval plan: 2 samples: 2 to-run, 0 full-cached, 0 partial-cached",
        "synthesizing alba.wav ...",
        "transcribing alba.wav ...",
        "synthesizing gps.wav ...",
        "transcribing gps.wav ...",
        "eval summary: 2 samples: 2 processed, 0 cached, 0 partial",
        "main: avg synthesis 0.000s, avg transcribe 0.000s (n=2)",
    ]
    # Resume is default-on: a second pass over the same outdir skips both
    # samples (one stderr line each, no synthesis/transcription liveness).
    runner.run_eval(samples, REF, "english_2026-04_24l", out, transcriber)
    err = capsys.readouterr().err

    assert _live_lines(err) == [
        "sidecar: none for alba.wav (qa results not inscribed)",
        "skipped (cached): alba.wav",
        "sidecar: none for gps.wav (qa results not inscribed)",
        "skipped (cached): gps.wav",
        "eval plan: 2 samples: 0 to-run, 2 full-cached, 0 partial-cached",
        "eval summary: 2 samples: 0 processed, 2 cached, 0 partial",
    ]


def test_empty_samples_raise_no_samples_error(tmp_path, monkeypatch) -> None:
    out, transcriber, _ = _setup(tmp_path, monkeypatch)
    with pytest.raises(runner.NoSamplesError, match="no audio files") as excinfo:
        runner.run_eval([], REF, "english_2026-04_24l", out, transcriber)
    assert isinstance(excinfo.value, ValueError)  # the CLI maps this to exit 2
    assert not (out / "audio").exists()  # raised before any output dir creation


def test_empty_transcript_gets_silence_note(tmp_path, monkeypatch) -> None:
    out = tmp_path / "eval"
    _write_sample(tmp_path / "corpus" / "silent.wav")
    calls = _stub_synth(monkeypatch)
    # Path-keyed fake: seed-0 WAV and the confirm WAV both transcribe empty,
    # so the confirm re-score also drops the (only) sentence.
    transcriber = FakeTranscriber({"silent": "  ", "silent.confirm-seed1": "  "})
    runner.run_eval(
        [tmp_path / "corpus" / "silent.wav"], REF, "english_2026-04_24l", out, transcriber
    )

    log = (out / "silent.log").read_text(encoding="utf-8")
    assert "notes: synthesis produced no usable audio\n" in log
    # An empty transcript scores as all-missing (WER 100%, 9 deletions of N9).
    assert "wer: 100.0% (S0 D9 I0 of N9)\n" in log
    # Every >=3-word sentence dropped -> the confirm flow fires (drop-only
    # trigger); the empty confirm transcript drops again -> FAIL (also via
    # the WER band). The dropped sentence's run texts are scrubbed (the stub
    # never fills chunk_stats), so the attribution renders (unmapped).
    assert 'dropped_sentences:\n  - "I turn left and buy flour at the market." (unmapped)\n' in log
    assert "confirm:\n  - seed 1: dropped\n" in log
    assert "verdict: FAIL\n" in log
    # The confirm WAV lands at a distinct path; the kept seed-0 WAV is never
    # clobbered (the README dispute procedure re-transcribes it).
    assert (out / "audio" / "silent.confirm-seed1.wav").exists()
    assert (out / "audio" / "silent.wav").exists()
    assert [(p.name, seed) for _, _, p, seed in calls] == [
        ("silent.wav", 0),
        ("silent.confirm-seed1.wav", 1),
    ]


def test_terminal_truncates_lists_log_keeps_full(tmp_path, monkeypatch, capsys) -> None:
    out = tmp_path / "eval"
    _write_sample(tmp_path / "corpus" / "wordy.wav")
    _stub_synth(monkeypatch)
    extras = " ".join(f"c{n}" for n in range(1, 13))
    transcriber = FakeTranscriber({"wordy": f"A B {extras}"})
    runner.run_eval(
        [tmp_path / "corpus" / "wordy.wav"], "A B", "english_2026-04_24l", out, transcriber
    )
    captured = capsys.readouterr()

    # Terminal: first 10 items, then the shared marker (no word indices).
    assert (
        'extra (12): "c1"  "c2"  "c3"  "c4"  "c5"  "c6"  "c7"  "c8"  "c9"  "c10"'
        "  ... +2 more (see log)" in captured.out
    )
    # Log: the full list with 1-based hyp word indices (a=1, b=2, c1=3...).
    log = (out / "wordy.log").read_text(encoding="utf-8")
    bullets = [line for line in log.splitlines() if line.startswith('  - "c')]
    assert bullets == [f'  - "c{n}" (hyp word {n + 2})' for n in range(1, 13)]


def test_nested_root_mirrors_tree_and_disambiguates(tmp_path, monkeypatch, capsys) -> None:
    """With root set, outputs mirror the relative tree and names stay distinct."""
    corpus = tmp_path / "corpus"
    for rel in ("a/voice.wav", "b/voice.wav", "top.wav"):
        _write_sample(corpus / rel)
    _stub_synth(monkeypatch)
    transcriber = FakeTranscriber("I turn left and buy flour at the market.")
    out = tmp_path / "eval"

    results = runner.run_eval(
        [corpus / "a/voice.wav", corpus / "b/voice.wav", corpus / "top.wav"],
        REF,
        "english_2026-04_24l",
        out,
        transcriber,
        root=corpus,
    )

    # Display names are relative paths: the two voice.wav rows stay distinct.
    assert [r.name for r in results] == ["a/voice.wav", "b/voice.wav", "top.wav"]
    # Logs and WAVs mirror the tree instead of colliding on one stem.
    assert (out / "a/voice.log").is_file()
    assert (out / "b/voice.log").is_file()
    assert (out / "top.log").is_file()
    assert (out / "audio/a/voice.wav").is_file()
    assert (out / "audio/b/voice.wav").is_file()
    assert (out / "audio/top.wav").is_file()
    assert (out / "a/voice.log").read_text(encoding="utf-8").startswith("sample: a/voice.wav\n")
    captured = capsys.readouterr()
    assert "=== a/voice.wav ===" in captured.out
    assert "log: " in captured.out


def test_no_root_keeps_flat_layout(tmp_path, monkeypatch) -> None:
    """Without root (single-file default) the layout is exactly the old flat one."""
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "sub" / "voice.wav")
    _stub_synth(monkeypatch)
    transcriber = FakeTranscriber("I turn left and buy flour at the market.")
    out = tmp_path / "eval"

    (results,) = runner.run_eval(
        [corpus / "sub" / "voice.wav"], REF, "english_2026-04_24l", out, transcriber
    )

    assert results.name == "voice.wav"
    assert (out / "voice.log").is_file()
    assert (out / "audio/voice.wav").is_file()


def _run_both_threads(tmp_path, monkeypatch, capsys, names=SAMPLE_NAMES):
    """Run the same corpus with thread=1 and thread=2; return (out1, out2)."""
    out, transcriber, _ = _setup(tmp_path, monkeypatch, names)
    samples = _samples(tmp_path / "corpus", names)
    runner.run_eval(samples, REF, "english_2026-04_24l", out, transcriber)
    first = capsys.readouterr().out
    out2 = tmp_path / "eval2"
    runner.run_eval(samples, REF, "english_2026-04_24l", out2, transcriber, thread=2)
    second = capsys.readouterr().out
    return out, out2, first, second


def test_thread2_matches_thread1_stdout_and_logs(tmp_path, monkeypatch, capsys) -> None:
    """The pipeline is output-identical to sequential: same blocks, same logs."""
    out, out2, first, second = _run_both_threads(tmp_path, monkeypatch, capsys)

    # The `log:` line embeds the outdir, so normalize it before comparing;
    # everything else (blocks, table, order) must be byte-identical.
    assert second.replace(str(out2), str(out)) == first
    for name in SAMPLE_NAMES:
        stem = name.removesuffix(".wav")
        norm1 = _normalize_timings((out / f"{stem}.log").read_text(encoding="utf-8"))
        norm2 = _normalize_timings((out2 / f"{stem}.log").read_text(encoding="utf-8"))
        assert norm2.replace(str(out2), str(out)) == norm1, stem


def test_thread2_results_keep_sample_order(tmp_path, monkeypatch, capsys) -> None:
    out, transcriber, _ = _setup(tmp_path, monkeypatch)
    samples = _samples(tmp_path / "corpus")

    results = runner.run_eval(samples, REF, "english_2026-04_24l", out, transcriber, thread=2)

    assert [r.name for r in results] == ["alba.wav", "chipcoach.wav", "coach.wav", "gps.wav"]


def test_bad_thread_count_raises_value_error(tmp_path, monkeypatch) -> None:
    out, transcriber, _ = _setup(tmp_path, monkeypatch)
    samples = _samples(tmp_path / "corpus")

    for bad in (0, 3, 4):
        with pytest.raises(ValueError, match="unsupported thread count"):
            runner.run_eval(samples, REF, "english_2026-04_24l", out, transcriber, thread=bad)


def test_thread2_propagates_transcriber_failure(tmp_path, monkeypatch) -> None:
    """A worker-side failure surfaces in the main thread (no hang, no swallow)."""
    out, _, _ = _setup(tmp_path, monkeypatch)
    samples = _samples(tmp_path / "corpus")

    class _Down:
        def transcribe(self, audio, language):
            raise RuntimeError("asr down")

    with pytest.raises(RuntimeError, match="asr down"):
        runner.run_eval(samples, REF, "english_2026-04_24l", out, _Down(), thread=2)


def test_thread2_propagates_synthesis_failure_and_releases_worker(tmp_path, monkeypatch) -> None:
    """A synth-side failure releases the worker (sentinel) before propagating."""
    out, transcriber, _ = _setup(tmp_path, monkeypatch)
    samples = _samples(tmp_path / "corpus")

    def boom(
        sample,
        text,
        language="english_2026-04_24l",
        seed=0,
        *,
        out_wav,
        warnings=None,
        chunk_stats=None,
    ):
        raise FileNotFoundError("voice gone")

    monkeypatch.setattr(synthesize, "synthesize_for_sample", boom)
    with pytest.raises(FileNotFoundError, match="voice gone"):
        runner.run_eval(samples, REF, "english_2026-04_24l", out, transcriber, thread=2)
    # The test completing at all proves no hang: the worker was joined.


# --- thread parity under the rating filter + validation (todo 9) ---

# HARD_STRESS's opening clause dropped (4 of 116 words): a whole-sentence
# drop whose WER stays under the 15% FAIL band, so the per-passage
# unconfirmed-drop WARN tier is reachable (same derivation as
# tests/test_eval_validation.py).
STRESS_DROP = HARD_STRESS_PASSAGE.removeprefix(HARD_STRESS_PASSAGE.split(";")[0] + "; ")

# Canned transcripts for the rating-filtered parity corpus. Every selected
# sample is sidecar-bearing (the rating gate skips sidecar-less samples), so
# the fake keys on the kept-WAV stems `<stem>-pocket_tts[...]` (T4/T6 gotcha).
RATING_TEXTS = {
    "beta-pocket_tts": REF,
    "beta-pocket_tts.clara": CLARA_PASSAGE,
    "beta-pocket_tts.hard-stress": HARD_STRESS_PASSAGE,
    # gamma: main PASS, clara empty -> WER 100% FAIL (worst-wins flip; the
    # all-sentences drop triggers a clean per-passage confirm).
    "gamma-pocket_tts": REF,
    "gamma-pocket_tts.clara": "",
    "gamma-pocket_tts.clara.confirm-seed1": CLARA_PASSAGE,
    "gamma-pocket_tts.hard-stress": HARD_STRESS_PASSAGE,
    # delta: main PASS, hard-stress drops its opening clause and the confirm
    # seed reproduces the full passage -> unconfirmed drop -> WARN.
    "delta-pocket_tts": REF,
    "delta-pocket_tts.clara": CLARA_PASSAGE,
    "delta-pocket_tts.hard-stress": STRESS_DROP,
    "delta-pocket_tts.hard-stress.confirm-seed1": HARD_STRESS_PASSAGE,
}

RATING_NAMES = ("alpha.wav", "beta.wav", "gamma.wav", "delta.wav")


def _rating_corpus(tmp_path: Path) -> list[Path]:
    """Four-sample corpus: alpha unrated (rating-skipped), beta/gamma/delta
    sidecar-bearing with ratings above the gate."""
    corpus = tmp_path / "corpus"
    for name in RATING_NAMES:
        _write_sample(corpus / name)
    (corpus / "beta.yaml").write_text("user_rating: 7\n", encoding="utf-8")
    (corpus / "gamma.yaml").write_text("user_rating: 6\n", encoding="utf-8")
    (corpus / "delta.yaml").write_text("user_rating: 8\n", encoding="utf-8")
    return [corpus / name for name in RATING_NAMES]


def _seed_beta_cache(sample: Path, outdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One fresh level-2 beta run into ``outdir``: writes the log whose
    validation sections turn the parity lane's beta resume into a full hit
    (PASS main + both passages)."""
    _stub_synth(monkeypatch)
    runner.run_eval(
        [sample],
        REF,
        "english_2026-04_24l",
        outdir,
        FakeTranscriber(RATING_TEXTS),
        high_validation=2,
    )


def test_thread2_rating_filtered_validation_parity(tmp_path, monkeypatch, capsys) -> None:
    """thread=2 stdout is byte-identical to thread=1 for a rating-filtered
    level-2 run mixing rating-skipped, cached, worst-wins-flip and
    per-passage-confirm samples; skipped slots keep their sample order."""
    samples = _rating_corpus(tmp_path)
    out = tmp_path / "eval"
    out2 = tmp_path / "eval2"
    # Seed beta's resume cache in BOTH lane outdirs (fresh level-2 runs, so
    # each lane's planning sees a full validation resume hit for beta).
    _seed_beta_cache(samples[1], out, monkeypatch)
    capsys.readouterr()
    _seed_beta_cache(samples[1], out2, monkeypatch)
    capsys.readouterr()

    # Lane 1 runs sequentially; lane 2 is pipelined (fresh stub +
    # transcriber each, same canned texts).
    calls1 = _stub_synth(monkeypatch)
    t1 = FakeTranscriber(RATING_TEXTS)
    res1 = runner.run_eval(
        samples, REF, "english_2026-04_24l", out, t1, high_validation=2, min_rating=6, thread=1
    )
    first = capsys.readouterr()

    calls2 = _stub_synth(monkeypatch)
    t2 = FakeTranscriber(RATING_TEXTS)
    res2 = runner.run_eval(
        samples, REF, "english_2026-04_24l", out2, t2, high_validation=2, min_rating=6, thread=2
    )
    second = capsys.readouterr()

    # Byte-identical stdout (the `log:` lines embed the outdir — normalize);
    # stderr may interleave under thread=2 and is not compared.
    assert second.out.replace(str(out2), str(out)) == first.out

    # The mix exercised every slot kind, in sample order: alpha
    # (rating-skipped) emits nothing, then beta (cached), gamma, delta.
    assert "=== alpha.wav ===" not in first.out
    positions = [first.out.index(f"=== {n} ===") for n in ("beta.wav", "gamma.wav", "delta.wav")]
    assert positions == sorted(positions)
    # PASS-validated (beta, hydrated from the cached log) ...
    assert "validation L2: hard-stress WER 0.0% CER 0.0% PASS\noverall verdict: PASS" in first.out
    # ... worst-wins flip (gamma: main PASS, clara FAIL) ...
    assert (
        "validation L1: clara WER 100.0% CER 100.0% FAIL\n"
        "validation L2: hard-stress WER 0.0% CER 0.0% PASS\n"
        "overall verdict: FAIL" in first.out
    )
    # ... and the per-passage confirm (delta: unconfirmed hard-stress drop).
    assert "overall verdict: WARN" in first.out

    # The ranking table: beta unmarked PASS first, delta's worst-wins WARN
    # (3.4%*) second, gamma's worst-wins FAIL (100.0%*) last.
    rows = first.out[first.out.index("rank  sample") :].splitlines()[2:]
    assert [row.split()[1] for row in rows] == ["beta.wav", "delta.wav", "gamma.wav"]
    assert [row.split()[-1] for row in rows] == ["PASS", "WARN", "FAIL"]
    assert [row.split()[2] for row in rows] == ["0.0%", "3.4%*", "100.0%*"]

    # Identical returned verdict sets (rating-skipped alpha absent in both).
    def sig(results):
        return [
            (
                r.name,
                r.verdict,
                r.final_verdict,
                r.overall_wer,
                r.validated_from_cache,
                [(rec.passage, rec.verdict, list(rec.confirm_results)) for rec in r.validation],
            )
            for r in results
        ]

    assert sig(res2) == sig(res1)
    assert [r.name for r in res1] == ["beta.wav", "gamma.wav", "delta.wav"]
    assert res1[0].validated_from_cache is True
    assert (res1[1].verdict, res1[1].final_verdict) == ("PASS", "FAIL")
    assert [(rec.passage, rec.verdict) for rec in res1[2].validation] == [
        ("clara", "PASS"),
        ("hard-stress", "WARN"),
    ]

    # Identical work in both lanes: beta re-synthesizes nothing (cached);
    # gamma and delta pay main + 2 validation + 1 confirm each.
    assert len(calls1) == len(calls2) == 8
    assert len(t1.calls) == len(t2.calls) == 8

    # Skipped-slot stderr lines exist in both lanes (order not asserted:
    # thread=2 liveness lines may interleave).
    for err in (first.err, second.err):
        assert "skipped (rating): alpha.wav" in err
        assert "skipped (cached): beta.wav" in err

    # The per-sample logs match too (timings normalized), beta's included:
    # lane 2's beta log is its own seed pass's output.
    for stem in ("beta", "gamma", "delta"):
        norm1 = _normalize_timings((out / f"{stem}.log").read_text(encoding="utf-8"))
        norm2 = _normalize_timings((out2 / f"{stem}.log").read_text(encoding="utf-8"))
        assert norm2.replace(str(out2), str(out)) == norm1, stem


# --- verdict-tier edges (T5) ---


def _result(wer: float, dropped: list[str] | None = None, **kwargs) -> runner.SampleResult:
    """A minimal SampleResult for verdict-property unit asserts."""
    score = Score(
        wer=wer,
        cer=wer,
        mispronounced=[],
        missing=[],
        extra=[],
        phrase_recall={},
        dropped_sentences=dropped or [],
    )
    return runner.SampleResult(
        sample=Path("x.wav"),
        name="x.wav",
        log=Path("x.log"),
        wav=Path("x.wav"),
        transcript="",
        score=score,
        language="english_2026-04_24l",
        seed=0,
        synthesis_s=0.0,
        transcribe_s=0.0,
        **kwargs,
    )


def test_verdict_exactly_15_percent_is_fail() -> None:
    assert _result(wer=runner.FAIL_WER_ABOVE).verdict == "FAIL"


def test_verdict_exactly_10_percent_unconfirmed_is_pass() -> None:
    assert _result(wer=runner.REVIEW_WER_ABOVE).verdict == "PASS"


def test_verdict_just_above_10_percent_is_review() -> None:
    assert _result(wer=0.1001).verdict == "REVIEW"


def test_verdict_unconfirmed_drop_is_warn() -> None:
    result = _result(wer=0.0, dropped=["Some sentence."])
    assert result.verdict == "WARN"


def test_verdict_confirmed_drop_is_fail() -> None:
    result = _result(
        wer=0.0,
        dropped=["Some sentence."],
        confirm_seeds=[1],
        confirm_results=["dropped"],
        confirmed=True,
    )
    assert result.verdict == "FAIL"


def test_verdict_clean_confirm_is_warn() -> None:
    result = _result(
        wer=0.0,
        dropped=["Some sentence."],
        confirm_seeds=[1],
        confirm_results=["clean"],
        confirmed=False,
    )
    assert result.verdict == "WARN"


def test_verdict_wer_band_beats_unconfirmed_drop() -> None:
    # FAIL-first precedence: wer >= 15% wins even with an unconfirmed drop.
    result = _result(wer=0.20, dropped=["Some sentence."])
    assert result.verdict == "FAIL"


def test_verdict_keyword_miss_is_review() -> None:
    result = _result(wer=0.0)
    result.score.keyword_recall = {"left": False}
    assert result.verdict == "REVIEW"


# --- seed-confirm flow (T9) ---

# Two-sentence reference for the confirm-flow tests: the short sentence drops
# at seed 0 while the long one survives, so WER = 3/21 (14.3%) stays under
# the 15% FAIL band and the verdict isolates the confirm outcome (WARN vs
# FAIL) instead of the WER band. Neither sentence contains a navigation
# keyword, so keyword_recall stays empty and cannot muddy the tiers.
CONFIRM_REF = (
    "Penguins eat fish. "
    "The remarkable engineering achievement of modern bridge construction "
    "continues to inspire architects all across the entire world today."
)
DROPPED_SENTENCE = "Penguins eat fish."
KEPT_TRANSCRIPT = (
    "The remarkable engineering achievement of modern bridge construction "
    "continues to inspire architects all across the entire world today."
)
FULL_TRANSCRIPT = (
    "Penguins eat fish. "
    "The remarkable engineering achievement of modern bridge construction "
    "continues to inspire architects all across the entire world today."
)


def _confirm_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stem: str, seed0_text: str, confirm_text: str
) -> tuple[Path, FakeTranscriber, list[tuple[str, str, Path, int]]]:
    """One-sample confirm-flow rig: tiny WAV, stub synth, path-keyed fake.

    The Transcriber protocol has no seed parameter, so the fake keys on the
    WAV stem: T5 writes the confirm WAV to ``<stem>.confirm-seed1.wav``.
    """
    out = tmp_path / "eval"
    _write_sample(tmp_path / "corpus" / f"{stem}.wav")
    calls = _stub_synth(monkeypatch)
    transcriber = FakeTranscriber({stem: seed0_text, f"{stem}.confirm-seed1": confirm_text})
    return out, transcriber, calls


def test_confirm_seed_also_drops_is_fail(tmp_path, monkeypatch) -> None:
    """(a) Drop at seed 0, confirm seed drops too -> FAIL (confirmed)."""
    out, transcriber, calls = _confirm_setup(
        tmp_path, monkeypatch, "penguin", KEPT_TRANSCRIPT, KEPT_TRANSCRIPT
    )
    (result,) = runner.run_eval(
        [tmp_path / "corpus" / "penguin.wav"], CONFIRM_REF, "english_2026-04_24l", out, transcriber
    )

    assert result.score.dropped_sentences == [DROPPED_SENTENCE]
    assert result.confirm_seeds == [1]
    assert result.confirm_results == ["dropped"]
    assert result.confirmed is True
    assert result.verdict == "FAIL"
    log = (out / "penguin.log").read_text(encoding="utf-8")
    assert "confirm:\n  - seed 1: dropped\n" in log
    assert "verdict: FAIL\n" in log
    # Confirm re-synthesis: full passage, seed 1, distinct WAV path; the
    # kept seed-0 WAV is never clobbered.
    assert [(p.name, seed) for _, _, p, seed in calls] == [
        ("penguin.wav", 0),
        ("penguin.confirm-seed1.wav", 1),
    ]
    assert calls[1][1] == CONFIRM_REF and calls[1][3] == 1
    assert (out / "audio" / "penguin.confirm-seed1.wav").exists()
    assert (out / "audio" / "penguin.wav").exists()


def test_confirm_seed_clean_is_warn(tmp_path, monkeypatch) -> None:
    """(b) Drop at seed 0, confirm seed clean -> WARN (unconfirmed)."""
    out, transcriber, calls = _confirm_setup(
        tmp_path, monkeypatch, "penguin", KEPT_TRANSCRIPT, FULL_TRANSCRIPT
    )
    (result,) = runner.run_eval(
        [tmp_path / "corpus" / "penguin.wav"], CONFIRM_REF, "english_2026-04_24l", out, transcriber
    )

    assert result.score.dropped_sentences == [DROPPED_SENTENCE]
    assert result.confirm_seeds == [1]
    assert result.confirm_results == ["clean"]
    assert result.confirmed is False
    assert result.verdict == "WARN"
    log = (out / "penguin.log").read_text(encoding="utf-8")
    assert "confirm:\n  - seed 1: clean\n" in log
    assert "verdict: WARN\n" in log
    assert "notes:\n" in log  # confirm succeeded: no failure note
    assert [(p.name, seed) for _, _, p, seed in calls] == [
        ("penguin.wav", 0),
        ("penguin.confirm-seed1.wav", 1),
    ]
    assert (out / "audio" / "penguin.confirm-seed1.wav").exists()
    assert (out / "audio" / "penguin.wav").exists()


def test_confirm_synth_failure_stays_warn_with_note(tmp_path, monkeypatch) -> None:
    """(c) Confirm synthesis raises -> WARN + confirm-synthesis-failed note."""
    out = tmp_path / "eval"
    _write_sample(tmp_path / "corpus" / "penguin.wav")
    calls: list[tuple[str, str, Path, int]] = []

    def flaky(
        sample,
        text,
        language="english_2026-04_24l",
        seed=0,
        *,
        out_wav,
        warnings=None,
        chunk_stats=None,
    ):
        calls.append((str(sample), text, Path(out_wav), seed))
        if seed != 0:
            raise RuntimeError("confirm synth down")
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b"\x00\x00" * 240)
        return out_wav

    monkeypatch.setattr(synthesize, "synthesize_for_sample", flaky)
    transcriber = FakeTranscriber({"penguin": KEPT_TRANSCRIPT})
    (result,) = runner.run_eval(
        [tmp_path / "corpus" / "penguin.wav"], CONFIRM_REF, "english_2026-04_24l", out, transcriber
    )

    assert result.verdict == "WARN"
    assert result.confirmed is False
    assert result.confirm_seeds == []  # nothing recorded for the failed seed
    assert result.confirm_results == []
    assert "confirm-synthesis-failed" in result.notes
    log = (out / "penguin.log").read_text(encoding="utf-8")
    assert "notes: confirm-synthesis-failed\n" in log
    assert "confirm:\n  - <none>\n" in log
    # The failed attempt still passed seed=1 to the synth seam; the
    # transcriber never saw the confirm WAV.
    assert [seed for *_, seed in calls] == [0, 1]
    assert len(transcriber.calls) == 1


def test_no_drop_skips_confirm_entirely(tmp_path, monkeypatch) -> None:
    """(d) Clean seed-0 transcript -> no confirm call at all."""
    out, transcriber, calls = _setup(tmp_path, monkeypatch, names=("alba.wav",))
    (result,) = runner.run_eval(
        [tmp_path / "corpus" / "alba.wav"], REF, "english_2026-04_24l", out, transcriber
    )

    assert result.verdict == "PASS"
    assert result.score.dropped_sentences == []
    assert result.confirm_seeds == []
    assert result.confirmed is False
    assert len(calls) == 1  # seed-0 synthesis only
    assert calls[0][3] == 0


def test_wer_band_fail_without_drop_skips_confirm(tmp_path, monkeypatch) -> None:
    """(e) WER-band FAIL (66.7%) without drops does NOT trigger confirm."""
    out, transcriber, calls = _setup(tmp_path, monkeypatch, names=("gps.wav",))
    (result,) = runner.run_eval(
        [tmp_path / "corpus" / "gps.wav"], REF, "english_2026-04_24l", out, transcriber
    )

    assert result.verdict == "FAIL"  # via the WER band, not a confirmed drop
    assert result.score.dropped_sentences == []
    assert result.confirm_seeds == []
    assert len(calls) == 1  # confirm is drop-only


def test_keyword_review_path_does_not_confirm(tmp_path, monkeypatch) -> None:
    """(f) Keyword-miss REVIEW path untouched: no drop, no confirm call."""
    out, transcriber, calls = _setup(tmp_path, monkeypatch, names=("coach.wav",))
    (result,) = runner.run_eval(
        [tmp_path / "corpus" / "coach.wav"], REF, "english_2026-04_24l", out, transcriber
    )

    assert result.verdict == "REVIEW"  # keyword "left" miss (WER 11.1%)
    assert result.score.dropped_sentences == []
    assert result.confirm_seeds == []
    assert len(calls) == 1


# --- validation rendering (todo 8): stdout block, .log sections, ranking ---

# Reference-unit counts for the validation passages (the wer: line's N).
N_CLARA = len(process_text(CLARA_PASSAGE).split())
N_STRESS = len(process_text(HARD_STRESS_PASSAGE).split())


def test_level0_stdout_and_log_untouched(tmp_path, monkeypatch, capsys) -> None:
    """Level 0 byte-identity: no validation stdout lines, no validation keys."""
    out, transcriber, _ = _setup(tmp_path, monkeypatch, names=("alba.wav",))
    sample = tmp_path / "corpus" / "alba.wav"
    runner.run_eval([sample], REF, "english_2026-04_24l", out, transcriber, high_validation=0)
    stdout = capsys.readouterr().out

    # The block ends at the pre-todo-8 render's last line (log:) — no
    # validation lines, no overall verdict line.
    assert stdout.endswith(f"log: {out / 'alba.log'}\n")
    assert not any(
        line.startswith(("validation ", "overall verdict:")) for line in stdout.splitlines()
    )
    log = (out / "alba.log").read_text(encoding="utf-8")
    assert log.endswith("notes:\n")
    assert not any(line.startswith(("validation:", "overall_")) for line in log.splitlines())


def test_validation_stdout_block_golden(tmp_path, monkeypatch, capsys) -> None:
    """Level-2 block: per-passage validation lines + overall verdict, verbatim."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "alba.wav")
    _stub_synth(monkeypatch)
    transcriber = FakeTranscriber(
        {
            "alba": REF,
            "alba-pocket_tts.clara": CLARA_PASSAGE,
            "alba-pocket_tts.hard-stress": HARD_STRESS_PASSAGE,
        }
    )
    runner.run_eval(
        [corpus / "alba.wav"], REF, "english_2026-04_24l", out, transcriber, high_validation=2
    )
    stdout = capsys.readouterr().out

    assert stdout == (
        f"=== alba.wav ===\n"
        f"score: WER 0.0% (S0 D0 I0)  CER 0.0%   verdict: PASS\n"
        f"{EXPECTED_PHRASES_ALBA}\n"
        f"mispronounced (0):\n"
        f"missing (0):\n"
        f"extra (0):\n"
        f"dropped (0):\n"
        f"confirm: not-run\n"
        f"log: {out / 'alba.log'}\n"
        f"validation L1: clara WER 0.0% CER 0.0% PASS\n"
        f"validation L2: hard-stress WER 0.0% CER 0.0% PASS\n"
        f"overall verdict: PASS\n"
    )


def test_validation_log_sections_golden(tmp_path, monkeypatch) -> None:
    """The .log validation group: sections + overall headers, verbatim."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "alba.wav")
    _stub_synth(monkeypatch)
    transcriber = FakeTranscriber(
        {
            "alba": REF,
            "alba-pocket_tts.clara": CLARA_PASSAGE,
            "alba-pocket_tts.hard-stress": HARD_STRESS_PASSAGE,
        }
    )
    runner.run_eval(
        [corpus / "alba.wav"], REF, "english_2026-04_24l", out, transcriber, high_validation=2
    )
    log = (out / "alba.log").read_text(encoding="utf-8")

    # The main-passage portion ends with the pre-todo-8 notes: key; the
    # validation group is appended strictly after it (never interleaved).
    assert "\nnotes:\nvalidation:\n" in log
    # v3 (plan T2): each section carries its per-passage fingerprint bullet.
    clara_fp = runner.compute_passage_fingerprint(
        REF, "english_2026-04_24l", "small", "faster-whisper", "clara", CLARA_PASSAGE
    )
    stress_fp = runner.compute_passage_fingerprint(
        REF, "english_2026-04_24l", "small", "faster-whisper", "hard-stress", HARD_STRESS_PASSAGE
    )
    assert log.endswith(
        "validation:\n"
        "  - passage: clara\n"
        f"    fingerprint: {clara_fp}\n"
        f"    reference: {CLARA_PASSAGE}\n"
        f"    wer: 0.0% (S0 D0 I0 of N{N_CLARA})\n"
        "    cer: 0.0%\n"
        "    verdict: PASS\n"
        f"    transcript: {CLARA_PASSAGE}\n"
        "    dropped: 0\n"
        "    confirm:\n"
        "      - <none>\n"
        "    notes:\n"
        "  - passage: hard-stress\n"
        f"    fingerprint: {stress_fp}\n"
        f"    reference: {HARD_STRESS_PASSAGE}\n"
        f"    wer: 0.0% (S0 D0 I0 of N{N_STRESS})\n"
        "    cer: 0.0%\n"
        "    verdict: PASS\n"
        f"    transcript: {HARD_STRESS_PASSAGE}\n"
        "    dropped: 0\n"
        "    confirm:\n"
        "      - <none>\n"
        "    notes:\n"
        "overall_wer: 0.0%\n"
        "overall_cer: 0.0%\n"
        "overall_verdict: PASS\n"
    )
    # Parser round-trip: the written sections parse back cleanly.
    body = runner.parse_log_body(out / "alba.log")
    assert body is not None
    assert [item["passage"] for item in body["validation"]] == ["clara", "hard-stress"]
    assert body["validation"][0]["verdict"] == "PASS"
    assert body["validation"][1]["counts"][3] == N_STRESS
    assert body["validation"][0]["fingerprint"] == clara_fp
    assert body["validation"][1]["fingerprint"] == stress_fp


def test_ranking_sorts_on_worst_wer(tmp_path, monkeypatch, capsys) -> None:
    """Fresh rows rank on worst-WER: main-PASS/Clara-FAIL below a worse main.

    alpha's main is a clean PASS but its clara validation fails (empty
    transcript -> WER 100% -> FAIL, worst-wins); beta's main is a 66.7%
    FAIL (no validation ever runs). alpha ranks BELOW beta despite the
    perfect main, and the table's WER/CER columns show the worst values
    while the 7-column format stays stable.
    """
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    for name in ("alpha.wav", "beta.wav"):
        _write_sample(corpus / name)
    _stub_synth(monkeypatch)
    transcriber = FakeTranscriber(
        {
            "alpha": REF,
            "alpha-pocket_tts.clara": "",
            "alpha-pocket_tts.clara.confirm-seed1": CLARA_PASSAGE,
            "beta": "I turn left",
        }
    )
    results = runner.run_eval(
        [corpus / "alpha.wav", corpus / "beta.wav"],
        REF,
        "english_2026-04_24l",
        out,
        transcriber,
        high_validation=1,
    )
    stdout = capsys.readouterr().out

    assert results[0].final_verdict == "FAIL"
    assert results[0].ranking_wer_cer == (1.0, 1.0)
    assert results[1].final_verdict == "FAIL"  # main-only (FAIL never validates)
    assert results[1].validation == []
    assert "validation L1: clara WER 100.0% CER 100.0% FAIL\noverall verdict: FAIL" in stdout
    # alpha's worst values (clara FAIL) differ from its main PASS: the `*`
    # worst marker lands on its WER cell; beta's row is unmarked.
    assert stdout.endswith(
        "\n\n"
        "rank  sample     WER      CER     missed  dropped  verdict\n"
        "----  ---------  -------  ------  ------  -------  -------\n"
        "1     beta.wav   66.7%    71.8%   6       0        FAIL\n"
        "2     alpha.wav  100.0%*  100.0%  0       0        FAIL\n"
    )


def test_validation_resume_stdout_byte_identical(tmp_path, monkeypatch, capsys) -> None:
    """Cached re-render: stdout byte-identical to the fresh run, logs present.

    The rerun's blocks and table re-render through ``_cached_block`` ->
    ``_sample_block`` and the parsed overall headers — the same bytes the
    fresh run emitted, validation lines included.
    """
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "alba.wav")
    _stub_synth(monkeypatch)
    transcriber = FakeTranscriber(
        {
            "alba": REF,
            "alba-pocket_tts.clara": CLARA_PASSAGE,
            "alba-pocket_tts.hard-stress": HARD_STRESS_PASSAGE,
        }
    )
    sample = corpus / "alba.wav"
    runner.run_eval([sample], REF, "english_2026-04_24l", out, transcriber, high_validation=2)
    first = capsys.readouterr().out
    assert "validation L2: hard-stress" in first

    results = runner.run_eval(
        [sample], REF, "english_2026-04_24l", out, transcriber, high_validation=2
    )
    captured = capsys.readouterr()

    assert captured.out == first
    assert _live_lines(captured.err) == [
        "sidecar: none for alba.wav (qa results not inscribed)",
        "skipped (cached): alba.wav",
        "eval plan: 1 samples: 0 to-run, 1 full-cached, 0 partial-cached",
        "validation L1: clara — 1 cached, 0 to-run",
        "validation L2: hard-stress — 1 cached, 0 to-run",
        "eval summary: 1 samples: 0 processed, 1 cached, 0 partial",
    ]
    (result,) = results
    assert result.validated_from_cache is True
    assert [r.passage for r in result.validation] == ["clara", "hard-stress"]
    assert [r.verdict for r in result.validation] == ["PASS", "PASS"]
    assert result.final_verdict == "PASS"
    assert result.overall_wer == 0.0


def test_corrupt_validation_section_reruns(tmp_path, monkeypatch, capsys) -> None:
    """A misidentified validation section is a miss that re-processes, no crash."""
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    _write_sample(corpus / "alba.wav")
    calls = _stub_synth(monkeypatch)
    transcriber = FakeTranscriber({"alba": REF, "alba-pocket_tts.clara": CLARA_PASSAGE})
    sample = corpus / "alba.wav"
    runner.run_eval([sample], REF, "english_2026-04_24l", out, transcriber, high_validation=1)
    capsys.readouterr()
    assert len(calls) == 2

    log = out / "alba.log"
    log.write_text(
        log.read_text(encoding="utf-8").replace("  - passage: clara\n", "  - passage: bogus\n"),
        encoding="utf-8",
    )
    assert runner.parse_log_body(log) is None

    results = runner.run_eval(
        [sample], REF, "english_2026-04_24l", out, transcriber, high_validation=1
    )
    captured = capsys.readouterr()

    assert len(calls) == 4  # main + clara re-synthesized
    assert "skipped (cached)" not in captured.err
    assert [record.passage for record in results[0].validation] == ["clara"]


def test_overall_headers_parse_and_fallback(tmp_path) -> None:
    """overall_*: parse from the log; absent headers fall back to main values."""
    log = tmp_path / "alba.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    record = runner.ValidationRecord(
        passage="clara",
        reference_text=CLARA_PASSAGE,
        sample=Path("alba.wav"),
        wav=Path("alba.wav"),
        transcript="",
        score=Score(wer=0.2, cer=0.1, mispronounced=[], missing=[], extra=[], phrase_recall={}),
        synthesis_s=0.0,
        transcribe_s=0.0,
    )
    result = runner.SampleResult(
        sample=Path("alba.wav"),
        name="alba.wav",
        log=log,
        wav=Path("alba.wav"),
        transcript="",
        score=Score(wer=0.042, cer=0.011, mispronounced=[], missing=[], extra=[], phrase_recall={}),
        language="english_2026-04_24l",
        seed=0,
        synthesis_s=0.0,
        transcribe_s=0.0,
        validation=[record],
    )
    runner._write_log(result, REF, source_sha256="a" * 64, high_validation=1)
    headers = runner.parse_log_headers(log, "alba.wav")
    assert headers is not None
    assert headers["overall_wer"] == 0.2
    assert headers["overall_cer"] == 0.1
    assert headers["overall_verdict"] == "FAIL"

    # Stripping the validation group removes the overall headers too: the
    # fallback serves the main values (old/level-0 logs never crash).
    text = log.read_text(encoding="utf-8")
    log.write_text(text[: text.index("validation:\n")], encoding="utf-8")
    headers = runner.parse_log_headers(log, "alba.wav")
    assert headers is not None
    assert headers["overall_wer"] == headers["wer"] == 0.042
    assert headers["overall_cer"] == headers["cer"] == 1.1 / 100
    assert headers["overall_verdict"] == headers["verdict"] == "PASS"


def test_worst_marker_pin(tmp_path, monkeypatch, capsys) -> None:
    """The ``*`` worst marker: only rows whose validation scored worse.

    Both mains PASS and both validate at level 1; only beta's clara fails
    (empty transcript -> WER 100% FAIL, worst-wins), so only beta's WER
    cell carries the ``*`` — alpha (overall == main) renders unmarked.
    """
    out = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    for name in ("alpha.wav", "beta.wav"):
        _write_sample(corpus / name)
    _stub_synth(monkeypatch)
    transcriber = FakeTranscriber(
        {
            "alpha": REF,
            "alpha-pocket_tts.clara": CLARA_PASSAGE,
            "beta": REF,
            "beta-pocket_tts.clara": "",
            "beta-pocket_tts.clara.confirm-seed1": CLARA_PASSAGE,
        }
    )
    samples = [corpus / "alpha.wav", corpus / "beta.wav"]
    runner.run_eval(samples, REF, "english_2026-04_24l", out, transcriber, high_validation=1)
    stdout = capsys.readouterr().out

    assert stdout.endswith(
        "\n\n"
        "rank  sample     WER      CER     missed  dropped  verdict\n"
        "----  ---------  -------  ------  ------  -------  -------\n"
        "1     alpha.wav  0.0%     0.0%    0       0        PASS\n"
        "2     beta.wav   100.0%*  100.0%  0       0        FAIL\n"
    )

    # The resumed table re-renders the same marker from the parsed rows.
    runner.run_eval(samples, REF, "english_2026-04_24l", out, transcriber, high_validation=1)
    assert capsys.readouterr().out == stdout


def _stub_synth_with_lines(monkeypatch) -> None:
    """Stub synthesize that honors run_lines (the runner sniffs the kwarg)."""

    def fake(
        sample,
        text,
        language="english_2026-04_24l",
        seed=0,
        *,
        out_wav,
        warnings=None,
        chunk_stats=None,
        run_lines=None,
    ):
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b"\x00\x00" * 240)
        if run_lines is not None:
            run_lines.append(f"run: ('english_2026-04_24l', None, None, {text!r})")
        return out_wav

    monkeypatch.setattr(synthesize, "synthesize_for_sample", fake)


def test_print_chunks_prepends_run_lines_on_fresh_block(
    tmp_path, monkeypatch, capsys
) -> None:
    """--print-chunks prints run lines before a freshly synthesized block."""
    out = tmp_path / "eval"
    sample = tmp_path / "corpus" / "alba.wav"
    _write_sample(sample)
    _stub_synth_with_lines(monkeypatch)
    transcriber = FakeTranscriber({"alba": TRANSCRIPTS["alba"]})

    runner.run_eval([sample], REF, "english_2026-04_24l", out, transcriber, print_chunks=True)
    stdout = capsys.readouterr().out

    assert stdout.splitlines()[0].startswith("run: ")
    assert stdout.index("run: ") < stdout.index("=== alba.wav ===")


def test_print_chunks_silent_by_default_and_on_cached_hits(
    tmp_path, monkeypatch, capsys
) -> None:
    """No flag means no run lines; a cached hit prints none even with the flag."""
    out = tmp_path / "eval"
    sample = tmp_path / "corpus" / "alba.wav"
    _write_sample(sample)
    _stub_synth_with_lines(monkeypatch)
    transcriber = FakeTranscriber({"alba": TRANSCRIPTS["alba"]})

    runner.run_eval([sample], REF, "english_2026-04_24l", out, transcriber)
    assert "run: " not in capsys.readouterr().out

    runner.run_eval([sample], REF, "english_2026-04_24l", out, transcriber, print_chunks=True)
    assert "run: " not in capsys.readouterr().out
