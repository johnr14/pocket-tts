"""Tests for preprocessing.normalizer (T5).

Covers the plan acceptance criteria a-f of sub-preprocessing T5 (GUARD G3:
diacritics, ZWJ and math symbols are never folded, stripped or remapped) plus
regressions for each mapping table of the normalize() pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from preprocessing.normalizer import normalize

# --- Plan acceptance criteria (a-f) ------------------------------------------


def test_ac_a_diacritics_preserved() -> None:
    assert normalize("j'ai été cœur") == "j'ai été cœur"


def test_ac_b_narrow_nbsp_becomes_space() -> None:
    assert normalize("Bonjour\u202f!") == "Bonjour !"


def test_ac_c_html_entities_unescaped() -> None:
    assert normalize("&amp;&lt;") == "&<"


def test_ac_d_math_symbols_untouched() -> None:
    assert normalize("3 × 4") == "3 × 4"


def test_ac_e_dashes_ellipsis_fraction_and_newlines() -> None:
    assert normalize("He said—really… ½ cup") == "He said-really... 1/2 cup"
    assert normalize("a\n\nb") == "a\n\nb"


def test_ac_f_zwj_preserved() -> None:
    assert "\u200d" in normalize("👨\u200d👩")


# --- Currency: positional, symbol before or after the number -----------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("$5", "5 dollars"),
        ("$5.50", "5.50 dollars"),
        ("5$", "5 dollars"),
        ("5€", "5 euros"),
        ("€5", "5 euros"),
        ("€5.50", "5.50 euros"),
        ("£5", "5 pounds"),
        ("5£", "5 pounds"),
    ],
)
def test_currency_symbol_becomes_spoken_word(raw: str, expected: str) -> None:
    assert normalize(raw) == expected


def test_currency_from_html_entity() -> None:
    assert normalize("5&euro;") == "5 euros"


# --- Guillemets: documented spacing « -> '" ' and » -> ' "' -----------------


def test_guillemets_become_padded_double_quotes() -> None:
    assert normalize("«bonjour»") == '" bonjour "'
    assert normalize("il dit « bonjour »") == 'il dit " bonjour "'


def test_single_guillemets() -> None:
    assert normalize("«x") == '" x'
    assert normalize("x»") == 'x "'


# --- Ligatures: presentation forms only --------------------------------------


@pytest.mark.parametrize("raw, expected", [("ﬁle", "file"), ("ﬂute", "flute")])
def test_presentation_ligatures_expanded(raw: str, expected: str) -> None:
    assert normalize(raw) == expected


@pytest.mark.parametrize("ch", ["œ", "æ", "Æ", "Œ"])
def test_linguistic_ligatures_preserved(ch: str) -> None:
    assert normalize(ch) == ch


# --- Invisible / control characters stripped (ZWJ excluded) ------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("\x00\x07a\x08", "a"),
        ("a\x0b\x0cb", "ab"),
        ("a\x0e\x1fb", "ab"),
        ("in\u00adterrupt", "interrupt"),
        ("a\u200bb", "ab"),
        ("a\u200cb", "ab"),
        ("\ufeffhello", "hello"),
        ("a\u200eb", "ab"),
        ("a\u200fb", "ab"),
        ("a\u202ab\u202c", "ab"),
    ],
)
def test_invisible_chars_stripped(raw: str, expected: str) -> None:
    assert normalize(raw) == expected


def test_zwj_cluster_intact() -> None:
    assert normalize("👨\u200d👩\u200d👧") == "👨\u200d👩\u200d👧"


# --- NBSP family -> single ASCII space ---------------------------------------


@pytest.mark.parametrize("ch", ["\u00a0", "\u202f", "\u2009", "\u2007", "\u2060"])
def test_nbsp_family_becomes_space(ch: str) -> None:
    assert normalize(f"a{ch}b") == "a b"


# --- Punctuation -> ASCII -----------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [("‘a’", "'a'"), ("“a”", '"a"'), ("‹a›", "'a'"), ("a–b", "a-b"), ("a—b", "a-b")],
)
def test_punctuation_becomes_ascii(raw: str, expected: str) -> None:
    assert normalize(raw) == expected


def test_double_apostrophe_artifact_collapses() -> None:
    # Given a doubled contraction apostrophe (I''m), when normalized,
    # then it collapses to a single apostrophe (I'm)
    assert normalize("I''m sure") == "I'm sure"
    assert normalize("we''re fine") == "we're fine"
    assert normalize("I'm fine") == "I'm fine"


# --- Math symbols preserved (G3) ---------------------------------------------


@pytest.mark.parametrize("ch", ["×", "²", "±", "≈"])
def test_math_symbols_preserved(ch: str) -> None:
    assert normalize(f"2{ch}3") == f"2{ch}3"


# --- Whitespace: space/tab runs collapse, newlines preserved exactly ---------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("a  b", "a b"),
        ("a\t\tb", "a b"),
        ("a \t b", "a b"),
        ("a  \n  b", "a \n b"),
        ("a\n\nb", "a\n\nb"),
        ("a\nb\nc", "a\nb\nc"),
    ],
)
def test_whitespace_collapse_keeps_newlines(raw: str, expected: str) -> None:
    assert normalize(raw) == expected


# --- NFC and html ------------------------------------------------------------


def test_nfc_composes_decomposed_input() -> None:
    assert normalize("e\u0301") == "é"


def test_html_entities_single_pass() -> None:
    assert normalize("&amp;lt;") == "&lt;"


def test_html_quote_entities() -> None:
    assert normalize("&quot;") == '"'
    assert normalize("&apos;") == "'"


# --- Pipeline order / integration --------------------------------------------


def test_full_pipeline_order() -> None:
    # « -> '" ' and » -> ' "' so «café» -> " café " (padded quote); the
    # following … -> ... then attaches directly to the closing quote.
    assert normalize("\ufeff«caf&eacute;»\u2026 5&euro;") == '" café "... 5 euros'


def test_stray_marker_passes_through_unparsed() -> None:
    # T10 splits <|...|> markers before calling normalize(); a stray marker
    # passes through unchanged (no marker parsing inside the normalizer).
    assert normalize("hi <|normalizer:off|> there") == "hi <|normalizer:off|> there"


def test_normalize_is_idempotent() -> None:
    sample = "\ufeff«caf&eacute;»\u2026 $5.50 and ½\n\nﬁle × 3"
    once = normalize(sample)
    assert normalize(once) == once


def test_empty_and_plain_ascii() -> None:
    assert normalize("") == ""
    assert normalize("Hello, world! 123.") == "Hello, world! 123."
