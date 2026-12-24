"""Offline tests for the eval reference-text corpus (plan todo 2).

No network, no models: pure constants + file loader.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pocket_tts_stream.eval_harness.corpus import (
    CLARA_PASSAGE,
    DEFAULT_PASSAGE,
    DIAGNOSTIC_PHRASES,
    FR_ALTERNATE_PASSAGE,
    HARD_STRESS_PASSAGE,
    load_reference,
)
from pocket_tts_stream.model_cache import ModelCache
from preprocessing.pipeline import build_runs


def test_diagnostic_phrases_present_in_default_passage() -> None:
    for phrase in DIAGNOSTIC_PHRASES:
        assert phrase in DEFAULT_PASSAGE, f"missing diagnostic phrase: {phrase!r}"


def test_trap_sentences_cover_planned_pitfalls() -> None:
    # hard G2P / long words
    for word in ("rural", "Worcestershire", "pharmaceutical", "sixth"):
        assert word in DEFAULT_PASSAGE
    # hard-G2P noun probe (todo 3: flower -> bouquet, see corpus.py)
    assert "flour" in DEFAULT_PASSAGE
    assert "bouquet" in DEFAULT_PASSAGE
    assert "flower" not in DEFAULT_PASSAGE
    # punctuation variety
    for punct in (",", ";", "?", "!", "'"):
        assert punct in DEFAULT_PASSAGE


def test_bouquet_swapped_into_flowers_old_registry_position() -> None:
    # todo 3: registry order is pinned — bouquet sits exactly where flower was.
    assert DIAGNOSTIC_PHRASES == [
        "turn left",
        "rural",
        "Worcestershire",
        "flour",
        "bouquet",
        "sixth",
    ]


def test_chunking_layout_gate_eight_runs_and_pair_in_one_run() -> None:
    # todo 3 gate: with the eval's exact build_runs kwargs (paragraph/120,
    # synthesize.py), the passage must produce 8 runs and the left/left
    # repeat pair must stay inside ONE run. Fails loudly on layout drift.
    runs = build_runs(
        DEFAULT_PASSAGE,
        default_voice="dummy.wav",
        default_style=None,
        default_language="english_2026-04_24l",
        voices_dir=None,
        expand_contractions=False,
        model_cache=ModelCache(),
        voicepack_index=None,
        emoji_mode="describe",
        normalize_on=True,
        chunk_mode="paragraph",
        max_chars=120,
        ellipsis_pause=True,
    )
    assert len(runs) == 8, f"expected 8 runs, got {len(runs)}"
    pair_runs = [r for r in runs if "It tells me to turn left. I turn left." in r.text]
    assert len(pair_runs) == 1, "left/left repeat pair must be inside ONE run"


def test_turn_left_repeat_appears_twice_in_distinct_positions() -> None:
    first = DEFAULT_PASSAGE.find("turn left")
    second = DEFAULT_PASSAGE.find("turn left", first + 1)
    assert first != -1
    assert second != -1
    assert first != second


def test_fr_alternate_is_shorter() -> None:
    assert len(FR_ALTERNATE_PASSAGE) < len(DEFAULT_PASSAGE)


def test_clara_passage_layout_gate() -> None:
    # todo 3 gate: CLARA_PASSAGE is marker-free, non-empty, 300-600 chars.
    assert CLARA_PASSAGE, "CLARA_PASSAGE must be non-empty"
    assert "<|" not in CLARA_PASSAGE, "CLARA_PASSAGE must be marker-free"
    assert 300 <= len(CLARA_PASSAGE) <= 600, (
        f"CLARA_PASSAGE length {len(CLARA_PASSAGE)} outside 300-600"
    )


def test_hard_stress_passage_layout_gate() -> None:
    # todo 3 gate: HARD_STRESS_PASSAGE is marker-free, 110-130 words,
    # speaker Theo, no "clara" in any casing (owner ruling 2026-09-14).
    assert HARD_STRESS_PASSAGE, "HARD_STRESS_PASSAGE must be non-empty"
    assert "<|" not in HARD_STRESS_PASSAGE, "HARD_STRESS_PASSAGE must be marker-free"
    words = HARD_STRESS_PASSAGE.split()
    assert 110 <= len(words) <= 130, f"HARD_STRESS_PASSAGE word count {len(words)} outside 110-130"
    assert "Theo" in HARD_STRESS_PASSAGE, "HARD_STRESS_PASSAGE must contain 'Theo'"
    assert "clara" not in HARD_STRESS_PASSAGE.lower(), (
        "HARD_STRESS_PASSAGE must not contain 'clara' in any casing"
    )


def test_hard_stress_passage_chunking_gate_seven_to_nine_runs_pair_in_one_run() -> None:
    # todo 3 gate: with the eval's exact build_runs kwargs (paragraph/120,
    # synthesize.py), the passage must produce 7-9 runs and the take-them
    # repeat pair must stay inside ONE run. Fails loudly on layout drift.
    runs = build_runs(
        HARD_STRESS_PASSAGE,
        default_voice="dummy.wav",
        default_style=None,
        default_language="english_2026-04_24l",
        voices_dir=None,
        expand_contractions=False,
        model_cache=ModelCache(),
        voicepack_index=None,
        emoji_mode="describe",
        normalize_on=True,
        chunk_mode="paragraph",
        max_chars=120,
        ellipsis_pause=True,
    )
    run_texts = [r.text for r in runs]
    assert 7 <= len(runs) <= 9, (
        f"HARD_STRESS_PASSAGE: expected 7-9 runs, got {len(runs)}; runs: {run_texts!r}"
    )
    pair = "Do you take them? I take them."
    pair_runs = [i for i, text in enumerate(run_texts) if pair in text]
    assert len(pair_runs) == 1, (
        f"HARD_STRESS_PASSAGE: repeat pair {pair!r} must be inside exactly ONE "
        f"run, found in runs {pair_runs}; runs: {run_texts!r}"
    )


def test_new_passages_distinct_from_each_other_and_default() -> None:
    assert CLARA_PASSAGE != DEFAULT_PASSAGE
    assert HARD_STRESS_PASSAGE != DEFAULT_PASSAGE
    assert CLARA_PASSAGE != HARD_STRESS_PASSAGE


def test_load_reference_default_still_returns_default_passage() -> None:
    # todo 3: adding the new passages must not touch load_reference(None).
    assert load_reference(None) == DEFAULT_PASSAGE


def test_load_reference_default(tmp_path: Path) -> None:
    assert load_reference(None) == DEFAULT_PASSAGE


def test_load_reference_round_trip(tmp_path: Path) -> None:
    ref = tmp_path / "ref.txt"
    ref.write_text("Custom reference text.\n", encoding="utf-8")
    assert load_reference(ref) == "Custom reference text.\n"


def test_load_reference_missing_file_names_path(tmp_path: Path) -> None:
    missing = tmp_path / "nope.txt"
    with pytest.raises(FileNotFoundError) as excinfo:
        load_reference(missing)
    assert str(missing) in str(excinfo.value)
