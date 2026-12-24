"""Tests for ``preprocessing.pause.ellipsis_to_pause`` (T2, subtitles-followups).

Covers the plan's eight acceptance cases (a)-(h): a run of ``…`` (U+2026, any
length) and a run of 2+ ASCII dots become ``" <|pause|> "``; single dots
(decimals, versions, abbreviations) stay literal; a well-formed ``<|…|>``
marker span survives byte-identical (a marker payload such as
``<|voice:x..y|>`` is never rewritten). Case (i) is the failure-scenario
proof: for the marker-carrying inputs, every ``<|…|>`` span of the input
reappears verbatim, in order, in the output (no marker payload is ever
mutated by the conversion).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from preprocessing.pause import ellipsis_to_pause

# Documented mirror of ``markers._MARKER_RE`` / ``pause._MARKER_SPAN_RE``:
# a marker span is ``<|`` + any run of non-``|`` chars + ``|>`` (never nested).
_SPAN_RE = re.compile(r"<\|[^|]*\|>")


def _marker_spans(text: str) -> list[str]:
    """Every ``<|…|>`` span of ``text``, in left-to-right order."""
    return _SPAN_RE.findall(text)


def _spans_preserved(text: str) -> None:
    """Property: every input marker span survives ``ellipsis_to_pause``
    byte-identical and in order (a new bare ``<|pause|>`` may be injected,
    but no existing span is ever mutated)."""
    out = ellipsis_to_pause(text)
    out_spans = iter(_marker_spans(out))
    for span in _marker_spans(text):
        assert span in out_spans, f"marker span {span!r} not preserved verbatim in {out!r}"


# --- Plan acceptance criteria (a)-(h) -----------------------------------------


def test_ac_a_ascii_triple_dots() -> None:
    # Given "hello ... world", when converted, then the 3-dot run becomes
    # " <|pause|> " and the adjacent single spaces make two spaces each side.
    assert ellipsis_to_pause("hello ... world") == "hello  <|pause|>  world"


def test_ac_b_single_ellipsis_char() -> None:
    # Given "a…b" (a single U+2026), when converted, then it becomes one pause.
    assert ellipsis_to_pause("a\u2026b") == "a <|pause|> b"


def test_ac_c_ellipsis_run_at_string_start() -> None:
    # Given "……x" (a run of U+2026 at the start of the string), when
    # converted, then the leading run becomes a single pause.
    assert ellipsis_to_pause("\u2026\u2026x") == " <|pause|> x"


@pytest.mark.parametrize(
    "text",
    [
        "3.0.2",  # dots inside a version number
        "e.g. fine",  # dots inside an abbreviation
    ],
)
def test_ac_d_single_dots_untouched(text: str) -> None:
    # Given a string whose dots are all single (a version / an abbreviation),
    # when converted, then it is returned unchanged.
    assert ellipsis_to_pause(text) == text


def test_ac_e_two_double_dot_runs() -> None:
    # Given "a..b..c" (two separate ".." runs), when converted, then each
    # run becomes its own pause.
    assert ellipsis_to_pause("a..b..c") == "a <|pause|> b <|pause|> c"


def test_ac_f_marker_payload_never_touched() -> None:
    # Given "<|voice:x..y|> ... z", when converted, then the marker span is
    # byte-identical (its "x..y" payload is not a pause) and exactly one
    # pause is injected from the real "..." gap that follows it.
    out = ellipsis_to_pause("<|voice:x..y|> ... z")
    assert out == "<|voice:x..y|>  <|pause|>  z"
    assert out.count("<|pause|>") == 1


def test_ac_g_pause_marker_preserved_and_gap_converted() -> None:
    # Given "A...<|pause:500|> B", when converted, then the real "..." gap
    # becomes a pause and the pre-existing "<|pause:500|>" marker survives
    # byte-identical.
    out = ellipsis_to_pause("A...<|pause:500|> B")
    assert out == "A <|pause|> <|pause:500|> B"


def test_ac_h_dotfree_input_is_identity() -> None:
    # Given a dot-free string, when converted, then it is returned unchanged.
    assert ellipsis_to_pause("hello, world") == "hello, world"


# --- Failure-scenario property (i): no marker payload is ever mutated --------


@pytest.mark.parametrize(
    "text",
    [
        "<|voice:x..y|> ... z",
        "A...<|pause:500|> B",
    ],
)
def test_i_every_input_marker_span_survives_verbatim(text: str) -> None:
    # Property proof over the two marker-carrying acceptance inputs: every
    # "<|…|>" span of the input reappears byte-identical (and in order) in
    # the output, so a marker payload is never rewritten by the conversion.
    _spans_preserved(text)
