"""Sentence / paragraph chunking with a configurable character budget.

``chunk`` groups the sentences produced by
:func:`preprocessing.segmentation.segment_sentences` into chunks of at most
``max_chars`` characters (the raw ``len()`` of the chunk text, markers
included). Paragraph boundaries (two or more newlines) always terminate a
chunk, so paragraphs never merge; a single newline stays inside a chunk.

A sentence longer than the budget is first split at clause boundaries —
``;``, ``:``, `````,``` and a spaced dash (`` - `` / `` – `` / `` — ``) —
that never fall inside a ``<|...|>`` marker, between two digits (``10:30``,
``1,000``, ``3,5``), or on a scheme / double colon (``https://``, ``std::``).
The delimiter stays attached to the part that ends with it, the parts are
re-batched up to the budget, and only a clause-boundary-free sentence is
hard-split at word boundaries, where a marker counts as one atomic word (a
piece may overshoot the budget to keep it intact) and a single word longer
than the budget is cut mid-word.

This module is pure text: no third-party or ``pocket-tts``/torch imports.
"""

from __future__ import annotations

import re
from typing import Final

from preprocessing.segmentation import (
    _MARKER_RE,
    ABBREVIATIONS,
    _block_sentences,
    _overlaps_marker,
    _split_blocks,
)

#: Default maximum characters per chunk (matches the reference
#: ``generate_stream.py`` ``--chunk-size`` default).
DEFAULT_MAX_CHARS: Final[int] = 120

_MODES: Final[frozenset[str]] = frozenset({"sentence", "paragraph"})

# ``;`` ``:`` ````,``: a single-character clause delimiter.
_CLAUSE_BREAK_RE: Final[re.Pattern[str]] = re.compile(r"[;:,]")
# A spaced dash (hyphen / en dash / em dash) between two words: a
# parenthetical pause. A line-start (bullet) dash or a word-glued dash does
# not match.
_DASH_BREAK_RE: Final[re.Pattern[str]] = re.compile(r"[ \t][\u2013\u2014-][ \t]")


def _clause_boundaries(sentence: str) -> list[int]:
    """Candidate clause-break positions inside ``sentence``, ascending.

    A position is the index of the first character of the part that
    follows the break; the delimiter (and, for a dash, its surrounding
    whitespace) stays with the part that ends at the break. Never a break
    inside a ``<|...|>`` marker, never a delimiter between two digits,
    never a leading delimiter, never a ``:`` of a scheme / double colon,
    and never a dash between two digits (a range).
    """
    marker_spans = [m.span() for m in _MARKER_RE.finditer(sentence)]
    positions: list[int] = []
    for m in _CLAUSE_BREAK_RE.finditer(sentence):
        start, end = m.span()
        if start == 0:
            continue
        if _overlaps_marker(marker_spans, start, end):
            continue
        before = sentence[start - 1]
        after = sentence[end] if end < len(sentence) else ""
        if before.isdigit() and after.isdigit():
            continue
        if m.group(0) == ":" and (before == ":" or after == ":" or after == "/"):
            continue
        positions.append(end)
    for m in _DASH_BREAK_RE.finditer(sentence):
        start, end = m.span()
        if _overlaps_marker(marker_spans, start, end):
            continue
        before = sentence[start - 1] if start > 0 else ""
        after = sentence[end] if end < len(sentence) else ""
        if before.isdigit() and after.isdigit():
            continue
        positions.append(end)
    return sorted(set(positions))


def _clause_parts(sentence: str, max_chars: int) -> list[str]:
    """Split ``sentence`` into atomic parts of at most ``max_chars`` chars
    (a marker-atomic piece may overshoot).

    A sentence within the budget is one part. Otherwise it splits at its
    clause boundaries (the delimiter stays with the part that ends there;
    a part head is stripped of leading spaces/tabs — a leading newline is
    kept) and a still-overlong part is split recursively. A part with no
    clause boundary at all hard-splits at word boundaries.
    """
    if len(sentence) <= max_chars:
        return [sentence]
    positions = _clause_boundaries(sentence)
    if not positions:
        return _hard_split(sentence, max_chars)
    parts: list[str] = []
    start = 0
    for pos in positions:
        if pos > start:
            parts.append(sentence[start:pos])
        start = pos
    if start < len(sentence):
        parts.append(sentence[start:])
    parts = [part.lstrip(" \t") for part in parts if part.strip()]
    if len(parts) == 1 and parts[0] == sentence:
        # Only a trailing delimiter: no progress — fall through to a hard
        # split so the recursion cannot repeat on the same text.
        return _hard_split(sentence, max_chars)
    out: list[str] = []
    for part in parts:
        if len(part) > max_chars:
            out.extend(_clause_parts(part, max_chars))
        else:
            out.append(part)
    return out


def _hard_split(sentence: str, max_chars: int) -> list[str]:
    """Last-resort split of a clause-boundary-free ``sentence`` into pieces
    of at most ``max_chars`` characters.

    Cuts at whitespace runs outside ``<|...|>`` markers; a marker straddling
    the budget extends the piece to the marker's end (a marker is never
    split, even when it alone exceeds the budget); a word longer than the
    budget is cut mid-word. A newline inside the cut run is preserved at
    the head of the following piece, so a single newline's style-revert
    semantics survive the split.
    """
    if len(sentence) <= max_chars:
        return [sentence]
    pieces: list[str] = []
    rest = sentence
    while len(rest) > max_chars:
        marker_spans = [m.span() for m in _MARKER_RE.finditer(rest)]
        limit = min(max_chars + 1, len(rest))
        cut = -1
        for i in range(limit - 1, 0, -1):
            if rest[i].isspace() and not any(ms <= i < me for ms, me in marker_spans):
                cut = i
                break
        if cut == -1:
            for a, b in marker_spans:
                if a < max_chars < b:
                    cut = b
                    break
        if cut == -1:
            cut = max_chars
        run_end = cut
        if cut < len(rest) and rest[cut].isspace():
            while run_end < len(rest) and rest[run_end].isspace():
                run_end += 1
        pieces.append(rest[:cut].rstrip())
        next_rest = rest[run_end:]
        if rest[cut:run_end].count("\n"):
            next_rest = "\n" + next_rest
        rest = next_rest.lstrip()
    if rest:
        pieces.append(rest)
    return pieces


def _join(a: str, b: str) -> str:
    """Join two parts with one space, unless a seam already has whitespace
    (in which case the original spacing — including a newline — is kept)."""
    if a[-1].isspace() or b[0].isspace():
        return a + b
    return a + " " + b


def _batch(parts: list[str], max_chars: int) -> list[str]:
    """Group consecutive ``parts`` into chunks of at most ``max_chars``
    characters; a part alone over the budget (a marker-atomic overshoot)
    keeps its own chunk."""
    chunks: list[str] = []
    current = ""
    for part in parts:
        if not current:
            current = part
        else:
            joined = _join(current, part)
            if len(joined) <= max_chars:
                current = joined
            else:
                chunks.append(current)
                current = part
    if current:
        chunks.append(current)
    return chunks


def _chunk_sentence_mode(text: str, abbreviations: frozenset[str], max_chars: int) -> list[str]:
    """One chunk per sentence; an overlong sentence yields one chunk per
    clause part (or per hard-split piece)."""
    chunks: list[str] = []
    for start, end in _split_blocks(text):
        for segment in _block_sentences(text[start:end], abbreviations):
            chunks.extend(_clause_parts(segment, max_chars))
    return chunks


def _chunk_paragraph_mode(text: str, abbreviations: frozenset[str], max_chars: int) -> list[str]:
    """Group whole sentences into chunks of at most ``max_chars`` characters.

    Paragraphs are processed separately, so chunks never cross a paragraph
    boundary. A sentence is atomic: it joins the current chunk only when the
    whole sentence fits; otherwise the current chunk is flushed first. An
    overlong sentence (longer than the budget) never merges a clause part
    backwards into the previous chunk — its parts are batched alone, so a
    chunk never starts with a dangling fragment like ``"Yesterday,"``."""
    chunks: list[str] = []
    for start, end in _split_blocks(text):
        current = ""
        for segment in _block_sentences(text[start:end], abbreviations):
            if len(segment) <= max_chars:
                if not current:
                    current = segment
                else:
                    joined = _join(current, segment)
                    if len(joined) <= max_chars:
                        current = joined
                    else:
                        chunks.append(current)
                        current = segment
            else:
                if current:
                    chunks.append(current)
                    current = ""
                batched = _batch(_clause_parts(segment, max_chars), max_chars)
                if not batched:
                    continue
                chunks.extend(batched[:-1])
                current = batched[-1]
        if current:
            chunks.append(current)
    return chunks


def chunk(
    text: str,
    mode: str = "paragraph",
    max_chars: int = DEFAULT_MAX_CHARS,
    abbreviations: frozenset[str] | None = None,
) -> list[str]:
    """Chunk ``text`` into pieces of at most ``max_chars`` characters.

    ``mode`` is ``"paragraph"`` (default: group whole consecutive sentences
    into chunks of at most ``max_chars`` characters — a sentence joins the
    current chunk only when it fits whole; an overlong sentence splits at
    clause boundaries into its own chunks, never merging a fragment
    backwards) or ``"sentence"`` (one chunk per sentence,
    with clause-boundary splitting of overlong sentences only). Paragraph
    boundaries (two or more newlines) always terminate a chunk, so
    paragraphs never merge; a single newline stays inside a chunk. Markers
    (``<|...|>``) are never split. ``abbreviations`` overrides
    :data:`preprocessing.segmentation.ABBREVIATIONS`.
    """
    if mode not in _MODES:
        raise ValueError(f"unknown chunking mode {mode!r}; expected 'sentence' or 'paragraph'")
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")
    abbrs = ABBREVIATIONS if abbreviations is None else abbreviations
    if mode == "paragraph":
        return _chunk_paragraph_mode(text, abbrs, max_chars)
    return _chunk_sentence_mode(text, abbrs, max_chars)
