"""Sentence segmentation with marker, decimal, and abbreviation protection.

``segment_sentences`` splits text into sentences, keeping the terminating
delimiter run (``.``/``!``/``?``) attached to the sentence it ends. A run of
delimiters is a split point only when it is (1) not inside a ``<|...|>``
marker, (2) not a decimal point (a single ``.`` with a digit on both sides),
and (3) not the period of a known abbreviation that is followed by a space
and a capital letter or an opening quote. Paragraph boundaries (two or more
newlines) always split and no segment ever crosses one; a single newline
stays inside a segment. An orphaned closing quote (a segment made only of
closing quotes) is appended to the preceding segment.

This module is pure text: no third-party or ``pocket-tts``/torch imports.
"""

from __future__ import annotations

import re
from typing import Final

#: Baseline abbreviations whose trailing period does not end a sentence.
#: Extensible: pass ``ABBREVIATIONS | {"your", "abbrs"}`` as the
#: ``abbreviations`` argument of :func:`segment_sentences` (and
#: :func:`preprocessing.chunker.chunk`).
ABBREVIATIONS: Final[frozenset[str]] = frozenset(
    {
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
)

# Markers never nest: the payload is any run of non-``|`` characters (G1).
_MARKER_RE = re.compile(r"<\|[^|]*\|>")
# A paragraph boundary is a run of two or more newlines; a single newline
# stays inside a segment.
_DBLNL_RE = re.compile(r"\n{2,}")
# Sentence delimiters: one or more of period / exclamation / question mark.
_DELIM_RE = re.compile(r"[.!?]+")
# Characters that may form an orphaned closing quote.
_CLOSE_QUOTES: Final[frozenset[str]] = frozenset({'"', "'"})


def _is_upper(ch: str) -> bool:
    """True for an uppercase letter (ASCII or accented, e.g. ``É``)."""
    return ch.isalpha() and ch.isupper()


def _is_opening_quote(ch: str) -> bool:
    return ch in {'"', "'"}


def _is_decimal(block: str, run_start: int, run_end: int) -> bool:
    """A decimal point: a single ``.`` with a digit on both sides."""
    if run_end - run_start != 1 or block[run_start] != ".":
        return False
    if run_start == 0 or run_end == len(block):
        return False
    return block[run_start - 1].isdigit() and block[run_end].isdigit()


def _word_before(block: str, run_start: int) -> str:
    """The whitespace-separated token immediately before the delimiter run."""
    before = block[:run_start].rstrip()
    if not before:
        return ""
    return before.rsplit(None, 1)[-1]


def _is_abbreviation(
    block: str, run_start: int, run_end: int, abbreviations: frozenset[str]
) -> bool:
    """True when the delimiter is the period of a known abbreviation and is
    followed by a space and a capital letter or an opening quote."""
    if run_end - run_start != 1 or block[run_start] != ".":
        return False
    if _word_before(block, run_start) not in abbreviations:
        return False
    after = block[run_end:]
    if not after or not after[0].isspace():
        return False
    rest = after.lstrip()
    if not rest:
        return False
    nxt = rest[0]
    return _is_upper(nxt) or _is_opening_quote(nxt)


def _is_boundary(block: str, run_end: int) -> bool:
    """A delimiter run ends a sentence when followed by whitespace or the
    end of the block. A marker right after a period does NOT split, keeping
    the marker attached to its sentence."""
    if run_end == len(block):
        return True
    return block[run_end].isspace()


def _overlaps_marker(marker_spans: list[tuple[int, int]], a: int, b: int) -> bool:
    return any(ms < b and a < me for ms, me in marker_spans)


def _is_orphan_quote(segment: str) -> bool:
    """True when a segment is made only of closing quotes (an orphaned
    closing quote dangling after a split)."""
    stripped = segment.strip()
    return bool(stripped) and set(stripped) <= _CLOSE_QUOTES


def _fix_orphan_segments(segments: list[str]) -> list[str]:
    """Append each orphaned closing quote to the preceding segment (always
    safe here: segments inside one block share one paragraph, so merging
    never crosses a paragraph boundary)."""
    fixed: list[str] = []
    for segment in segments:
        if _is_orphan_quote(segment) and fixed:
            fixed[-1] = fixed[-1].rstrip() + segment
            continue
        fixed.append(segment)
    return fixed


def _block_sentences(block: str, abbreviations: frozenset[str]) -> list[str]:
    """Split one block (which contains no ``\\n\\n``) into clean sentence
    strings: delimiter runs with the marker / decimal / abbreviation
    protections, plus the orphaned-quote fix."""
    if not block.strip():
        return []
    marker_spans = [m.span() for m in _MARKER_RE.finditer(block)]
    spans: list[tuple[int, int]] = []
    cursor = 0
    for m in _DELIM_RE.finditer(block):
        run_start, run_end = m.span()
        if _overlaps_marker(marker_spans, run_start, run_end):
            continue
        if _is_decimal(block, run_start, run_end):
            continue
        if _is_abbreviation(block, run_start, run_end, abbreviations):
            continue
        if not _is_boundary(block, run_end):
            continue
        if block[cursor:run_end].strip():
            spans.append((cursor, run_end))
        cursor = run_end
    if block[cursor:].strip():
        spans.append((cursor, len(block)))
    segments = [block[s:e].strip() for s, e in spans]
    return _fix_orphan_segments(segments)


def _split_blocks(text: str) -> list[tuple[int, int]]:
    """Spans of ``text`` split on paragraph boundaries, where a boundary
    inside a marker does not count (markers are atomic)."""
    marker_spans = [m.span() for m in _MARKER_RE.finditer(text)]
    blocks: list[tuple[int, int]] = []
    start = 0
    for m in _DBLNL_RE.finditer(text):
        if not _overlaps_marker(marker_spans, m.start(), m.end()):
            blocks.append((start, m.start()))
            start = m.end()
    blocks.append((start, len(text)))
    return [s for s in blocks if text[s[0] : s[1]].strip()]


def segment_sentences(text: str, abbreviations: frozenset[str] | None = None) -> list[str]:
    """Split ``text`` into sentences.

    Splits on ``[.!?]+`` runs, keeping the delimiter attached to the sentence
    it ends. Never splits inside a ``<|...|>`` marker, never across a
    paragraph boundary (two or more newlines), and never at a decimal point
    or after a known abbreviation followed by a space and a capital or an
    opening quote. A single newline stays inside a segment; an orphaned
    closing quote is appended to the preceding sentence. ``abbreviations``
    overrides :data:`ABBREVIATIONS` (pass ``ABBREVIATIONS | {…}`` to extend).
    Returns the sentences in order, stripped of surrounding whitespace.
    """
    abbrs = ABBREVIATIONS if abbreviations is None else abbreviations
    sentences: list[str] = []
    for start, end in _split_blocks(text):
        sentences.extend(_block_sentences(text[start:end], abbrs))
    return sentences
