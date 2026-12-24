"""T9 — sentence segmentation (R2) + sentence/paragraph chunking (R3).

Covers the plan acceptance criteria (a) abbreviation/decimal/closing-quote
behavior, (b) paragraph boundaries never merge and long paragraphs split at
sentence boundaries, (c) the default ``max_chars=120`` and the clause-boundary
split of overlong sentences; plus the Must-NOT guarantees (never split inside
a ``<|...|>`` marker, never across a paragraph boundary) and the
extensibility of the ``ABBREVIATIONS`` set.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# The project is a virtual (unpackaged) one, so `uv run pytest` does not put
# the project root on sys.path (only `python -c` does). Ensure it, idempotently.
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from preprocessing.chunker import chunk
from preprocessing.segmentation import ABBREVIATIONS, segment_sentences

BASELINE_ABBREVIATIONS = {
    "Dr",
    "Mr",
    "Mrs",
    "Ms",
    "Sr",
    "Jr",
    "St",
    "vs",
    "etc",
    "Prof",
    "M",
    "Mme",
    "Mlle",
    "av",
    "n°",
    "vol",
    "p",
    "pp",
    "fig",
    "ex",
    "cf",
}


# --- R2: segmentation ------------------------------------------------------


def test_abbreviation_period_does_not_end_sentence() -> None:
    # Given "Mr. Smith went home. He said "hi"." (Mr is an abbreviation),
    # when segmented, then the period after Mr does not split, but the
    # period after "home" does, yielding exactly 2 sentences
    result = segment_sentences('Mr. Smith went home. He said "hi".')
    assert result == ["Mr. Smith went home.", 'He said "hi".']


def test_decimal_point_is_not_a_split_point() -> None:
    # Given "3.14 blah." (a decimal number), when segmented,
    # then the decimal point is not a split and the text stays one sentence
    assert segment_sentences("3.14 blah.") == ["3.14 blah."]


def test_closing_quote_stays_attached_to_sentence() -> None:
    # Given a sentence ending in a quoted phrase and a period,
    # when segmented, then the closing quote stays with the sentence
    assert segment_sentences('He said "hi".') == ['He said "hi".']


def test_marker_inside_sentence_is_never_split() -> None:
    # Given a <|voice:x|> marker inside a sentence, when segmented,
    # then the marker stays intact inside its owning segment
    assert segment_sentences("He said <|voice:x|> hello.") == ["He said <|voice:x|> hello."]


def test_period_inside_marker_payload_is_protected() -> None:
    # Given a marker whose payload contains a period, when segmented,
    # then the period inside the marker never splits the sentence
    assert segment_sentences("A <|voice:x.y|> B.") == ["A <|voice:x.y|> B."]


def test_segment_never_crosses_paragraph_boundary() -> None:
    # Given text containing a \n\n paragraph boundary, when segmented,
    # then no emitted segment crosses the boundary
    segments = segment_sentences("first para line\n\nsecond para")
    assert len(segments) == 2
    for segment in segments:
        assert "\n\n" not in segment


def test_single_newline_stays_inside_segment() -> None:
    # Given a single \n inside the text (no \n\n, no delimiter),
    # when segmented, then the \n stays inside the segment
    assert segment_sentences("line one\nline two") == ["line one\nline two"]


def test_orphaned_closing_quote_appended_to_preceding_sentence() -> None:
    # Given a period followed by a lone closing quote, when segmented,
    # then the orphaned quote is appended to the preceding sentence
    assert segment_sentences('He said hi. "') == ['He said hi."']


# --- R3: chunking (char budget, clause-aware) ---------------------------------


def test_paragraphs_never_merge() -> None:
    # Given "para one\n\npara two", when chunked,
    # then each paragraph is its own chunk and no chunk crosses the boundary
    chunks = chunk("para one\n\npara two")
    assert chunks == ["para one", "para two"]
    for chunk_text in chunks:
        assert "\n\n" not in chunk_text


def test_paragraphs_do_not_merge_even_when_they_fit_the_budget() -> None:
    # Given two short paragraphs that would fit one chunk's budget,
    # when chunked with the default max_chars, then they never merge
    chunks = chunk("one two\n\nthree four", max_chars=120)
    assert chunks == ["one two", "three four"]


def test_long_paragraph_splits_at_sentence_boundary() -> None:
    # Given a paragraph of three short sentences and a budget that fits
    # each sentence but not two of them, when chunked, then it splits at
    # sentence boundaries only (no mid-sentence breaks)
    chunks = chunk("one two. three four. five six.", max_chars=12)
    assert chunks == ["one two.", "three four.", "five six."]


def test_overlong_sentence_hard_splits_when_no_clause_boundary() -> None:
    # Given a paragraph whose middle sentence exceeds the char budget and
    # has no clause boundary, when chunked, then that sentence hard-splits
    # at word boundaries (the other sentences stay intact)
    chunks = chunk("one two. three four. five six.", max_chars=10)
    assert chunks == ["one two.", "three", "four.", "five six."]
    assert all(len(c) <= 10 for c in chunks)


def test_short_sentences_merge_within_budget() -> None:
    # Given three short sentences that fit the default budget, when chunked
    # in the default paragraph mode, then they merge into one chunk
    chunks = chunk("one two. three four. five six.")
    assert chunks == ["one two. three four. five six."]


def test_default_max_chars_is_120() -> None:
    # Given a 120-char sentence and a 121-char sentence, when chunked with
    # the default max_chars, then the 120-char one is one chunk and the
    # 121-char one hard-splits into two
    assert len(chunk("w" * 119 + ".")) == 1
    assert len(chunk("w" * 120 + ".")) == 2


def test_boundaryless_overlong_sentence_hard_splits_at_word_boundaries() -> None:
    # Given two boundary-less overlong sentences and a 2-char budget,
    # when chunked in sentence mode, then each hard-splits at word
    # boundaries into pieces of at most the budget
    chunks = chunk("a b c d. e f g h.", mode="sentence", max_chars=2)
    assert chunks == ["a", "b", "c", "d.", "e", "f", "g", "h."]
    assert all(len(c) <= 2 for c in chunks)


def test_marker_is_never_split_even_when_it_alone_exceeds_the_budget() -> None:
    # Given a marker that itself contains a space and a budget smaller
    # than the marker, when chunked, then the marker stays intact in its
    # own chunk (atomicity beats the budget)
    chunks = chunk("a <|voice:my voice|> b", max_chars=3)
    assert chunks == ["a", "<|voice:my voice|>", "b"]


def test_overlong_sentence_splits_at_clause_boundaries() -> None:
    # Given a single sentence over the default char budget containing a
    # comma, when chunked in sentence mode, then it splits at the comma
    # (the delimiter stays with the part that ends there) and both parts
    # fit the budget
    a = "alpha beta gamma delta" * 4
    b = "epsilon zeta eta theta" * 4
    sentence = a + ", " + b + "."
    chunks = chunk(sentence, mode="sentence")
    assert chunks == [a + ",", b + "."]
    assert all(len(c) <= 120 for c in chunks)
    # and the words are all preserved, in order
    assert " ".join(" ".join(chunks).split()) == " ".join(sentence.split())


def test_colon_between_digits_is_not_a_boundary() -> None:
    # Given an overlong sentence whose only colon is inside a time
    # (10:30), when chunked, then the time stays intact in one chunk
    sentence = "it was 10:30 when " + " ".join(["word"] * 25) + "."
    chunks = chunk(sentence)
    assert sum("10:30" in c for c in chunks) == 1
    assert all(len(c) <= 120 for c in chunks)


@pytest.mark.parametrize("numeral", ["3,5", "1,000"])
def test_digit_comma_is_not_a_boundary(numeral: str) -> None:
    # Given an overlong sentence containing a digit-comma-digit (a decimal
    # or thousands separator), when chunked, then the numeral stays intact
    sentence = f"the ratio {numeral} of one hundred " + " ".join(["word"] * 25) + "."
    chunks = chunk(sentence)
    assert sum(numeral in c for c in chunks) == 1
    assert all(len(c) <= 120 for c in chunks)


def test_comma_inside_marker_is_not_a_boundary() -> None:
    # Given an overlong sentence with a comma only inside a marker payload,
    # when chunked, then the marker stays intact in a single chunk
    marker = "<|voice:John, the great|>"
    sentence = "hello " + marker + " " + " ".join(["word"] * 30) + " bye."
    chunks = chunk(sentence)
    assert sum(marker in c for c in chunks) == 1
    assert all(len(c) <= 120 for c in chunks)


@pytest.mark.parametrize("dash", [" - ", " \u2013 ", " \u2014 "])
def test_spaced_dash_is_a_clause_boundary(dash: str) -> None:
    # Given an overlong sentence containing a spaced dash (hyphen / en /
    # em), when chunked, then it splits at the dash, which stays with the
    # part that ends there
    a = " ".join(["alpha"] * 12)
    b = " ".join(["beta"] * 12)
    sentence = a + dash + b + "."
    chunks = chunk(sentence)
    assert chunks == [a + dash, b + "."]
    assert all(len(c) <= 120 for c in chunks)


def test_overlong_sentence_parts_are_rebatched_to_the_budget() -> None:
    # Given one overlong sentence with two commas whose clause parts
    # (a+"," and b+",") together fit the budget, when chunked, then the
    # parts re-batch into fewer chunks than parts, each within the budget
    a = " ".join(["alpha"] * 10)
    b = " ".join(["beta"] * 10)
    c = " ".join(["gamma"] * 16)
    sentence = a + ", " + b + ", " + c + "."
    chunks = chunk(sentence)
    assert chunks == [a + ", " + b + ",", c + "."]
    assert all(len(chunk_text) <= 120 for chunk_text in chunks)


def test_single_newline_stays_inside_chunk() -> None:
    # Given a single \n inside the text (no \n\n), when chunked,
    # then the \n stays inside the chunk
    chunks = chunk("line one\nline two")
    assert chunks == ["line one\nline two"]


def test_sentence_mode_one_chunk_per_sentence() -> None:
    # Given two sentences in sentence mode, when chunked,
    # then there is one chunk per sentence
    chunks = chunk("alpha beta gamma. delta.", mode="sentence")
    assert chunks == ["alpha beta gamma.", "delta."]


def test_unknown_mode_raises_value_error() -> None:
    # Given a mode that is neither sentence nor paragraph, when chunking,
    # then a ValueError is raised
    with pytest.raises(ValueError, match="mode"):
        chunk("hello", mode="bogus")


def test_nonpositive_max_chars_raises_value_error() -> None:
    # Given a max_chars below 1, when chunking,
    # then a ValueError is raised
    with pytest.raises(ValueError, match="max_chars"):
        chunk("hello", max_chars=0)


# --- ABBREVIATIONS contract --------------------------------------------------


def test_abbreviation_set_contains_baseline_and_is_extensible() -> None:
    # Given the module-level ABBREVIATIONS constant, when imported,
    # then it contains the full baseline set and can be extended: a new
    # abbreviation passed in is honored by segment_sentences
    assert BASELINE_ABBREVIATIONS <= ABBREVIATIONS
    extended = ABBREVIATIONS | {"U"}
    assert segment_sentences("U. Next one.", abbreviations=extended) == ["U. Next one."]
    # and without the extension the same period DOES split
    assert segment_sentences("U. Next one.") == ["U.", "Next one."]
