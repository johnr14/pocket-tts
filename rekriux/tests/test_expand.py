"""T8 — per-language contraction/acronym expansion (G4-safe).

``preprocessing.expand.expand`` is a pure, stateless function: the on/off
gate (``--expand-contractions`` / ``<|expansion:on|off|>``) is owned by
T7/T10 and arrives as the plain ``enabled`` argument. Covers plan
acceptance criteria a–d, the full EN standard set, the plan's exact FR
key list, word-boundary safety (no corruption of embedded tokens, no
``M.`` match inside a longer word), French-elision preservation (G4/D13:
``j'ai`` / ``l'homme`` / ``d'Orsay`` stay as-is), idempotence, the
``enabled=False`` no-op (function-level AC c), unknown-language no-op
(AC d), and per-language map isolation (a language's map is never applied
to another language's text).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# The project is a virtual (unpackaged) one, so `uv run pytest` does not
# put the project root on sys.path (only `python -c` does). Ensure it,
# idempotently.
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from preprocessing.expand import expand

# --- Plan acceptance criteria -------------------------------------------------


def test_ac_a_en_dont_expands() -> None:
    # Given English text with expansion enabled, when expanded,
    # then don't becomes "do not"
    assert expand("don't", "en", enabled=True) == "do not"
    assert expand("I don't care", "en", enabled=True) == "I do not care"


def test_ac_a_en_double_contraction_expands() -> None:
    # Given the double contraction couldn't've, when expanded,
    # then it becomes "could not have"
    assert expand("couldn't've", "en", enabled=True) == "could not have"
    assert expand("He couldn't've known", "en", enabled=True) == "He could not have known"


def test_ac_b_fr_acronym_expands() -> None:
    # Given French text with expansion enabled, when expanded,
    # then M. becomes Monsieur
    assert expand("M. Smith", "fr", enabled=True) == "Monsieur Smith"


def test_ac_b_fr_elisions_never_reverted_g4() -> None:
    # Given French elisions, when expanded,
    # then they stay exactly as-is (G4: no j'ai -> je ai, no l'homme -> le homme)
    assert expand("j'ai", "fr", enabled=True) == "j'ai"
    assert expand("l'homme", "fr", enabled=True) == "l'homme"
    assert expand("j'ai vu l'homme", "fr", enabled=True) == "j'ai vu l'homme"


def test_ac_c_disabled_is_noop() -> None:
    # Given the gate off (function-level AC c: enabled defaults to False),
    # when expand is called,
    # then the input object is returned unchanged with no processing at all
    text = "don't M. j'ai"
    assert expand(text, "en") is text
    assert expand(text, "fr", enabled=False) is text


def test_ac_d_de_without_map_is_unchanged() -> None:
    # Given German (no map; fused forms out of scope) with expansion enabled,
    # when expanded,
    # then the text is unchanged
    assert expand("don't", "de", enabled=True) == "don't"
    assert expand("M. Smith", "german_24l", enabled=True) == "M. Smith"


# --- EN standard set -----------------------------------------------------------


@pytest.mark.parametrize(
    "source, expected",
    [
        ("can't", "cannot"),
        ("won't", "will not"),
        ("it's", "it is"),
        ("I'm", "I am"),
        ("you're", "you are"),
        ("we're", "we are"),
        ("they're", "they are"),
        ("isn't", "is not"),
        ("aren't", "are not"),
        ("wasn't", "was not"),
        ("weren't", "were not"),
        ("didn't", "did not"),
        ("doesn't", "does not"),
        ("gonna", "going to"),
        ("wanna", "want to"),
        ("gotta", "got to"),
        ("'em", "them"),
        ("ma'am", "madam"),
    ],
)
def test_en_standard_set(source: str, expected: str) -> None:
    # Given an EN standard-set token, when expanded,
    # then it becomes its spoken form
    assert expand(source, "en", enabled=True) == expected


# --- FR plan key list ----------------------------------------------------------


@pytest.mark.parametrize(
    "source, expected",
    [
        ("M.", "Monsieur"),
        ("Mme", "Madame"),
        ("Mlle", "Mademoiselle"),
        ("Dr", "Docteur"),
        ("etc.", "et cetera"),
        ("av.", "avenue"),
    ],
)
def test_fr_plan_keys(source: str, expected: str) -> None:
    # Given a plan-listed French acronym/abbreviation, when expanded,
    # then it becomes its spoken form
    assert expand(source, "fr", enabled=True) == expected


# --- Word-boundary safety ------------------------------------------------------


def test_fr_acronym_not_matched_inside_longer_token() -> None:
    # Given an acronym glued to more word characters (before or after),
    # when expanded,
    # then it stays unchanged (standalone-token match only)
    assert expand("M.onsieur", "fr", enabled=True) == "M.onsieur"
    assert expand("xM. y", "fr", enabled=True) == "xM. y"


def test_fr_period_after_bare_key_is_kept() -> None:
    # Given a bare key (Dr) followed by a sentence period, when expanded,
    # then the key expands and the trailing period survives
    assert expand("Dr. Smith", "fr", enabled=True) == "Docteur. Smith"
    assert expand("etc.", "fr", enabled=True) == "et cetera"


def test_en_contraction_boundary_at_sentence_end() -> None:
    # Given a contraction immediately before a full stop, when expanded,
    # then it expands and the period survives
    assert expand("don't.", "en", enabled=True) == "do not."
    assert expand("it's.", "en", enabled=True) == "it is."


def test_en_embedded_tokens_not_corrupted() -> None:
    # Given contraction-shaped text embedded in a longer token,
    # when expanded,
    # then it stays unchanged (no corruption of names/fused forms)
    assert expand("sdon't", "en", enabled=True) == "sdon't"
    assert expand("hand'em", "en", enabled=True) == "hand'em"
    assert expand("ma'am's", "en", enabled=True) == "ma'am's"


# --- G4: French elision preservation -------------------------------------------


def test_fr_elisions_and_names_preserved_in_sentence() -> None:
    # Given a French sentence full of elisions and an elided name,
    # when expanded,
    # then none of it is touched (G4/D13)
    text = "j'ai vu l'homme au musée d'Orsay"
    assert expand(text, "fr", enabled=True) == text


# --- Idempotence -----------------------------------------------------------------


@pytest.mark.parametrize(
    "text, language",
    [
        ("I don't know; I couldn't've guessed. Ma'am, 'em all!", "en"),
        ("M. Dupont, Mme Dupond, Mlle Martin, Dr Martin, av. de Paris, etc.", "fr"),
    ],
)
def test_idempotent(text: str, language: str) -> None:
    # Given expandable text, when expanded twice,
    # then the second expansion is a no-op
    once = expand(text, language, enabled=True)
    assert expand(once, language, enabled=True) == once


# --- enabled=False no-op, every language -----------------------------------------


@pytest.mark.parametrize(
    "language", ["en", "fr", "it", "pt", "de", "es", "english", "french_24l", "zz"]
)
def test_enabled_false_returns_input_object(language: str) -> None:
    # Given any language with the gate off, when expand is called,
    # then the input object itself is returned (no processing at all)
    text = "don't M. j'ai"
    assert expand(text, language, enabled=False) is text


# --- Unknown language no-op --------------------------------------------------------


def test_unknown_language_unchanged_when_enabled() -> None:
    # Given a language with no map and an unknown code, when enabled,
    # when expanded,
    # then the text is unchanged
    assert expand("don't", "zz", enabled=True) == "don't"
    assert expand("M.", "klingon", enabled=True) == "M."


# --- Per-language map isolation -----------------------------------------------------


def test_map_never_cross_applied() -> None:
    # Given a token from another language's map, when expanded under a
    # different language,
    # then it stays unchanged (a language's map applies only to that language)
    assert expand("M. Smith", "en", enabled=True) == "M. Smith"
    assert expand("don't", "fr", enabled=True) == "don't"
    assert expand("gonna", "fr", enabled=True) == "gonna"
    assert expand("M.", "de", enabled=True) == "M."


# --- pocket-tts full-name aliases ----------------------------------------------------


@pytest.mark.parametrize(
    "language, source, expected",
    [
        ("english", "don't", "do not"),
        ("english_2026-04", "don't", "do not"),
        ("english_2026-01", "don't", "do not"),
        ("french_24l", "M.", "Monsieur"),
        ("french", "M.", "Monsieur"),
        ("italian", "Sig.", "Sig."),
        ("portuguese", "Sr.", "Sr."),
        ("spanish_24l", "M.", "M."),
        ("german_24l", "don't", "don't"),
    ],
)
def test_full_name_language_aliases(language: str, source: str, expected: str) -> None:
    # Given a pocket-tts full language name, when expanded,
    # then the matching short-code map applies (IT/PT hooks empty, DE/ES none)
    assert expand(source, language, enabled=True) == expected


# --- Case sensitivity ------------------------------------------------------------------


def test_case_sensitive_matching() -> None:
    # Given capitalized/lowercased forms that are not map keys, when expanded,
    # then they stay unchanged (matching is case-sensitive)
    assert expand("Don't", "en", enabled=True) == "Don't"
    assert expand("m.", "fr", enabled=True) == "m."
    assert expand("DR", "fr", enabled=True) == "DR"
