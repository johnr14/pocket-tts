"""Metric-core vectors for the eval harness (plan: wer-validation, todo 3).

Covers the required acceptance vectors: identical -> 0, single S/D/I each
classified, spoken-form equivalences ($5 / 3:30 PM), the CJK CER path, the
empty-hypothesis edge (WER 1.0, all words missing, no div-zero), and
phrase-recall probing against the corpus registry.
"""

from __future__ import annotations

import sys

import pytest

from pocket_tts_stream.eval_harness import metrics
from pocket_tts_stream.eval_harness.corpus import DIAGNOSTIC_PHRASES
from pocket_tts_stream.eval_harness.metrics import (
    canonicalize_numbers,
    is_cer_language,
    normalize_text,
    process_text,
    score,
)


def _jiwer_available() -> bool:
    try:
        import jiwer  # noqa: F401
    except ImportError:
        return False
    return True


requires_jiwer = pytest.mark.skipif(
    not _jiwer_available(),
    reason="jiwer not installed (eval extra absent); run: uv sync --extra eval",
)


# --- normalizer + canonicalization (no jiwer needed) ---


def test_normalize_lowercase_punctuation_contractions():
    assert normalize_text("Hello, World!") == "hello world"
    assert normalize_text("Don't stop — it's 5.") == "do not stop it is 5"
    assert normalize_text("Déjà Vu!") == "déjà vu"  # French accents survive
    # CJK punctuation becomes a space (consistent both sides; jiwer counts
    # spaces as characters, so a dropped mark is a real CER difference).
    assert normalize_text("你好，世界。") == "你好 世界"


def test_canonicalize_numbers_vectors():
    assert canonicalize_numbers("it costs $5") == "it costs 5 dollars"
    assert canonicalize_numbers("five dollars") == "5 dollars"
    assert canonicalize_numbers("we leave at 3:30 pm") == "we leave at 3 30 pm"
    assert canonicalize_numbers("three thirty pm") == "3 30 pm"
    assert canonicalize_numbers("20% off") == "20 percent off"
    assert canonicalize_numbers("twenty three") == "23"
    assert canonicalize_numbers("fifty nine") == "59"


def test_process_text_pipeline_order():
    # normalize first, then canonicalization: "$5." survives the punctuation
    # strip (keeps $), then becomes "5 dollars".
    assert process_text("It's $5.") == "it is 5 dollars"
    assert process_text("3:30 PM") == "3 30 pm"


def test_normalize_splits_dot_time_separator():
    # Whisper emits "3.30pm" / "3.30 p.m.": the dot must split before the
    # punctuation strip glues it to "330".
    assert normalize_text("meet at 3.30pm") == "meet at 3 30pm"
    # "p.m." lands spaced at this stage ("p m"); canonicalize collapses it.
    assert normalize_text("at 3.30 p.m. by the gate") == "at 3 30 p m by the gate"


def test_canonicalize_relaxed_time_units_spelling():
    assert canonicalize_numbers("3 30pm") == "3 30 pm"
    assert canonicalize_numbers("2 km") == "2 kilometers"
    assert canonicalize_numbers("two kilometres") == "2 kilometers"
    assert canonicalize_numbers("one kilometre") == "1 kilometers"
    assert canonicalize_numbers("300 metres") == "300 meters"
    assert canonicalize_numbers("harbour street") == "harbor street"


def test_process_text_dot_time_full_pipeline():
    assert process_text("3.30pm") == "3 30 pm"
    assert process_text("3.30 p.m.") == "3 30 pm"


def test_canonicalize_hundred_multiplier():
    # T4: hundred-scale refs lost S+I errors to the 0-59-only table.
    assert canonicalize_numbers("three hundred meters") == "300 meters"
    assert canonicalize_numbers("one hundred twenty three") == "123"
    # A bare "hundred" with no preceding number word passes through.
    assert canonicalize_numbers("a hundred") == "a hundred"


def test_canonicalize_digit_ordinals_only():
    # T4 / owner decision 13b = B: digit forms fold, word ordinals stay.
    assert process_text("6th") == "6"
    assert process_text("Take the 2nd exit") == "take the 2 exit"
    assert process_text("sixth") == "sixth"
    for word, digit in (("1st", "1"), ("2nd", "2"), ("3rd", "3"), ("11th", "11"), ("21st", "21")):
        assert process_text(word) == digit, word


def test_canonicalize_neighbourhood_spelling():
    # T4: the en-GB/en-US split scored 39x as a substitution in eval_out.
    assert canonicalize_numbers("neighbourhood watch") == "neighborhood watch"


def test_keyword_needle_two_forms():
    # The needle must match the canonicalized digit form, never a substring
    # like "six" (which would false-HIT the fricative trap's failure mode).
    assert metrics._keyword_needle("sixth") == {"sixth", "6"}
    assert metrics._keyword_needle("second") == {"second", "2"}
    assert metrics._keyword_needle("two") == {"two", "2"}
    assert metrics._keyword_needle("left") == {"left"}


def test_keyword_recall_sixth_hits_on_digit_ordinal():
    # An ASR "6th" emission (canonicalized to "6") must not false-MISS a
    # real "sixth" in the reference.
    result = score("Take the sixth street", "take the 6th street", "en")
    assert result.keyword_recall["sixth"] is True


def test_language_routing():
    for lang in ("zh", "ja", "ko", "th", "zh-CN", "chinese_2026-04_24l"):
        assert is_cer_language(lang), lang
    for lang in ("en", "fr", "english_2026-04_24l", "french_2026-04_24l", None, ""):
        assert not is_cer_language(lang), lang


# --- jiwer-aligned scoring vectors ---


@requires_jiwer
def test_identical_scores_zero():
    result = score("The cat sat on the mat.", "the cat sat on the mat", "en")
    assert result.wer == 0.0
    assert result.cer == 0.0
    assert result.mispronounced == []
    assert result.missing == []
    assert result.extra == []


@requires_jiwer
def test_single_substitution_classified():
    result = score("the cat sat", "the bat sat", "en")
    assert result.wer == pytest.approx(1 / 3)
    assert result.mispronounced == [("cat", "bat")]
    assert result.missing == []
    assert result.extra == []


@requires_jiwer
def test_single_deletion_classified():
    result = score("the cat sat", "the sat", "en")
    assert result.wer == pytest.approx(1 / 3)
    assert result.missing == ["cat"]
    assert result.mispronounced == []
    assert result.extra == []


@requires_jiwer
def test_single_insertion_classified():
    result = score("the cat sat", "the big cat sat", "en")
    assert result.wer == pytest.approx(1 / 3)  # 1 insertion / 3 reference words
    assert result.extra == ["big"]
    assert result.mispronounced == []
    assert result.missing == []


@requires_jiwer
def test_fillers_count_as_insertions():
    # Fillers are not normalized away: an inserted "uh" is a real error
    # (plan console UX shows `extra (1): "uh"`).
    result = score("the cat sat", "uh the cat sat", "en")
    assert result.extra == ["uh"]


@requires_jiwer
def test_spoken_money_and_time_equivalence_score_zero():
    assert score("it costs $5", "it costs five dollars", "en").wer == 0.0
    assert score("we leave at 3:30 PM", "we leave at three thirty pm", "en").wer == 0.0


@requires_jiwer
def test_relaxed_variants_score_zero():
    # Observed Whisper spellings from real eval logs: dot-separated times
    # with glued am/pm, unit abbreviations, en-GB spellings.
    assert score("we leave at 3:30 PM", "we leave at 3.30pm", "en").wer == 0.0
    assert score("we leave at 3:30 PM", "we leave at 3.30 p.m.", "en").wer == 0.0
    assert score("two kilometres ahead", "2 km ahead", "en").wer == 0.0
    assert score("in 300 metres", "in 300 meters", "en").wer == 0.0
    assert score("onto Harbor Street", "onto Harbour Street", "en").wer == 0.0


@requires_jiwer
def test_french_path_is_wer():
    result = score("bonjour le monde", "bonjour les mondes", "fr")
    assert result.wer == pytest.approx(2 / 3)
    assert result.mispronounced == [("le", "les"), ("monde", "mondes")]


# --- CJK CER path ---


@requires_jiwer
def test_cjk_identical_cer_zero():
    result = score("你好世界", "你好世界", "zh")
    assert result.cer == 0.0
    assert result.wer == 0.0
    assert result.mispronounced == []
    assert result.missing == []
    assert result.extra == []


@requires_jiwer
def test_cjk_single_char_substitution():
    result = score("你好世界", "你好世代", "zh")
    assert result.cer == pytest.approx(0.25)
    assert result.mispronounced == [("界", "代")]
    assert result.missing == []
    assert result.extra == []


# --- empty-edge contract (no jiwer needed: guarded before the import) ---


def test_empty_hypothesis_all_missing_no_crash():
    result = score("the cat sat", "", "en")
    assert result.wer == 1.0
    assert result.missing == ["the", "cat", "sat"]
    assert result.mispronounced == []
    assert result.extra == []


def test_empty_reference_all_extra_bounded():
    result = score("", "hello world", "en")
    assert result.wer == 1.0  # bounded convention (jiwer alone is unbounded)
    assert result.extra == ["hello", "world"]
    assert result.missing == []


def test_both_empty_zero():
    result = score("", "", "en")
    assert result.wer == 0.0
    assert result.cer == 0.0
    assert result.mispronounced == []
    assert result.missing == []
    assert result.extra == []


# --- phrase recall ---


@requires_jiwer
def test_phrase_recall_keys_match_registry():
    # Corpus-agnostic: keys are exactly the registered phrases, values bool
    # (empty registry before corpus.py lands, real entries after).
    result = score("hello world", "hello world", "en")
    assert list(result.phrase_recall) == list(DIAGNOSTIC_PHRASES)
    assert all(isinstance(v, bool) for v in result.phrase_recall.values())


@requires_jiwer
def test_phrase_recall_hits_and_misses(monkeypatch):
    monkeypatch.setattr(
        metrics, "DIAGNOSTIC_PHRASES", ["I turn left", "3:30 PM", "flour and flower"]
    )
    result = score(
        "I turn left at 3:30 PM then buy flour",
        "i turn left at three thirty pm then buy flower",
        "en",
    )
    assert result.phrase_recall["I turn left"] is True
    # time canonicalization: "3:30 PM" -> "3 30 pm" vs "three thirty pm"
    assert result.phrase_recall["3:30 PM"] is True
    assert result.phrase_recall["flour and flower"] is False


@requires_jiwer
def test_phrase_recall_respects_token_boundaries(monkeypatch):
    monkeypatch.setattr(metrics, "DIAGNOSTIC_PHRASES", ["turn left"])
    result = score("turn left", "turn lefty", "en")
    assert result.phrase_recall["turn left"] is False


@requires_jiwer
def test_phrase_recall_requires_repeat_count(monkeypatch):
    monkeypatch.setattr(metrics, "DIAGNOSTIC_PHRASES", ["turn left"])
    ref = "It tells me to turn left. I turn left."
    assert score(ref, ref, "en").phrase_recall["turn left"] is True
    dropped = score(ref, "It tells me to turn left.", "en")
    assert dropped.phrase_recall["turn left"] is False


@requires_jiwer
def test_real_corpus_self_scores_zero_all_phrases_hit():
    from pocket_tts_stream.eval_harness.corpus import DEFAULT_PASSAGE

    result = score(DEFAULT_PASSAGE, DEFAULT_PASSAGE, "en")
    assert result.wer == 0.0
    assert result.mispronounced == []
    assert all(result.phrase_recall.values())


# --- sentence-drop detection (T1) ---


@requires_jiwer
def test_drop_span_branch():
    # >= 80% of the sentence's words lie in delete spans.
    result = score("And somehow, I end up here. We proceed.", "We proceed", "en")
    assert result.dropped_sentences == ["And somehow, I end up here."]
    assert result.deleted_spans == [(0, 6)]


@requires_jiwer
def test_drop_content_word_fallback_branch():
    # jiwer masks the deletes as substitutions; the content-word multiset
    # check still flags the sentence (the span branch alone would miss it).
    result = score(
        "The galaxy orbits quietly today. Birds sing loudly.",
        "the the the the the the. Birds sing loudly",
        "en",
    )
    assert result.dropped_sentences == ["The galaxy orbits quietly today."]


@requires_jiwer
def test_drop_cjk_path_skipped():
    # The word-sentence model does not transfer to CJK character alignment.
    result = score("你好世界。再见朋友。", "你好世界", "zh")
    assert result.dropped_sentences == []


@requires_jiwer
def test_drop_empty_hypothesis_full_range_span():
    result = score("the cat sat on the mat", "", "en")
    assert result.dropped_sentences == ["the cat sat on the mat"]
    assert result.deleted_spans == [(0, 6)]


@requires_jiwer
def test_drop_mr_abbreviation_no_false_positive():
    # "Mr." splits the sentence, but the 2-word fragment can never fire
    # (MIN_SENTENCE_WORDS gates both branches).
    result = score("Meet Mr. Smith today.", "Meet Smith today", "en")
    assert result.dropped_sentences == []


@requires_jiwer
def test_drop_repeated_sentence_greedy_multiset():
    # One transcript occurrence serves the first copy; the second copy's
    # content words are consumed -> flagged (deterministic attribution).
    ref = "Turn left at the corner. Turn left at the corner."
    result = score(ref, "Turn left at the corner.", "en")
    assert result.dropped_sentences == ["Turn left at the corner."]


@requires_jiwer
def test_drop_short_sentence_never_fires():
    # A 2-word sentence can never fire either branch.
    result = score("Hello there world. Hi friend.", "Hello there world", "en")
    assert result.dropped_sentences == []


# --- failure path: jiwer missing -> actionable ImportError ---


def test_score_without_jiwer_raises_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "jiwer", None)
    with pytest.raises(ImportError, match=r"uv sync --extra eval"):
        score("the cat sat", "the bat sat", "en")
