"""Apply the emoji mode (strip / describe / keep) to text with marker protection.

``apply_emoji`` is a pure, stateless function: the mode is a plain argument
(the "persists until the next ``<|set_emoji|>`` or newline" statefulness is
owned by the marker scanner / pipeline, T7/T10). Marker payloads
(``<|...|>``) are preserved byte-identically in every mode (G3).

The ``emoji`` package (a declared dependency; 2.15.0 per uv.lock) supplies
the canonical names for ``describe`` and the authoritative ZWJ-cluster
tokenization for ``strip``. If it cannot be imported (G13), ``strip``
degrades to a codepoint-range fallback and ``describe`` degrades to
``keep`` with a single module-level warning. Exotic tokens (URLs,
@mentions, #hashtags, CJK runs) always pass through untouched, logged at
most once per distinct token per call.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

try:
    import emoji as _emoji
except ImportError:
    _emoji = None

logger = logging.getLogger(__name__)

_MODES = frozenset({"strip", "describe", "keep"})

# Markers never nest: the payload is any run of non-``|`` characters (G1).
_MARKER_RE = re.compile(r"<\|[^|]*\|>")

# Exotic tokens pass through in every mode (R20); one DEBUG log per
# distinct token per call, deduped to avoid spamming repeated tokens.
_EXOTIC_RE = re.compile(
    r"https?://\S+"
    r"|@\w+"
    r"|\#\w+"
    r"|[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]+"
)

_ZWJ = "\u200d"
_VS15 = "\ufe0e"
_VS16 = "\ufe0f"
# Variation selectors a matched emoji may carry after its last codepoint.
# (The package's tokenizer silently drops a trailing VS, so spans are
# extended over it here to keep ``strip`` from orphaning the selector.)
_TRAILING_VS = "\ufe0e\ufe0f"

# Fallback emoji detection for when the ``emoji`` package is unavailable.
# Default-emoji-presentation codepoints (always emoji): the big pictograph
# blocks plus the two isolated pictographs outside them.
_EP = (
    "\U0001f1e6-\U0001f1ff"  # regional indicator pairs
    "\U0001f300-\U0001f5ff"
    "\U0001f600-\U0001f64f"
    "\U0001f680-\U0001f6ff"
    "\U0001f900-\U0001f9ff"
    "\U0001fa00-\U0001faff"
    "\U0001f004\U0001f0cf"
)
# Default-text-presentation codepoints: count as emoji only when the
# variation selector-16 explicitly requests emoji presentation (a bare
# or VS15-qualified occurrence is text and must survive).
_TP = (
    "\u2600-\u26ff"
    "\u2700-\u27bf"
    "\u2300-\u23ff"
    "\u2b00-\u2bff"
    "\u2194\u2195\u2199-\u219e\u21a9\u21aa"
    "\u2328\u23cf\u23ed-\u23ef"
    "\u203c\u2049\u2934\u2935"
    "\u25aa\u25ab\u25b6\u25c0\u25fb-\u25fe"
)
# An emoji base (optionally with its variation selector) followed by any
# number of ZWJ-joined continuations: a ZWJ cluster is one unit. The
# keycap and ©️/®️ forms are their own alternatives.
_EP_ATOM = f"[{_EP}][{_VS15}{_VS16}]?"
_TP_ATOM = f"[{_TP}]{_VS16}"
_ATOM = f"(?:{_EP_ATOM}|{_TP_ATOM})"
_FALLBACK_RE = re.compile(
    f"(?:[#*0-9]{_VS16}\u20e3|[\u00a9\u00ae]{_VS16}|{_ATOM}(?:{_ZWJ}{_ATOM})*)"
)

_warned_missing_emoji = False


@dataclass(frozen=True, slots=True)
class _Span:
    """One emoji occurrence in a text span, with its resolved name if any."""

    start: int
    end: int
    name: str | None


def _canonical_name(data: Any) -> str | None:
    """The canonical name carried by an ``EMOJI_DATA`` entry: its ``en``
    field with the colon delimiters removed and spaces replaced by
    underscores (the package stores e.g. ``:grinning_face_with_smiling_eyes:``)."""
    if not isinstance(data, dict):
        return None
    name = data.get("en")
    if not isinstance(name, str) or not name:
        return None
    return name.strip(":").replace(" ", "_") or None


def _name_for_match(match: Any) -> str | None:
    """Canonical name for a package emoji match. ZWJ cluster matches that
    have no single package entry (they expose an ``emojis`` list of their
    components) are named from the components, underscore-joined; a match
    whose name cannot be resolved yields None so the caller keeps the glyph."""
    subs = getattr(match, "emojis", None) or [match]
    parts = [n for n in (_canonical_name(s.data) for s in subs) if n is not None]
    return "_".join(parts) if parts else None


def _find_emoji_spans(text: str) -> list[_Span]:
    """Locate every emoji in ``text`` (non-overlapping, in order)."""
    if _emoji is None:
        return [_Span(m.start(), m.end(), None) for m in _FALLBACK_RE.finditer(text)]
    spans: list[_Span] = []
    for token in _emoji.analyze(text, non_emoji=False):
        match = token.value
        end = match.end
        while end < len(text) and text[end] in _TRAILING_VS:
            end += 1
        spans.append(_Span(match.start, end, _name_for_match(match)))
    return spans


def _rewrite(text: str, spans: list[_Span], use_names: bool) -> str:
    """Rebuild ``text`` with each span removed (strip) or replaced by its
    name (describe; the glyph itself when no name could be resolved)."""
    out: list[str] = []
    pos = 0
    for span in spans:
        out.append(text[pos : span.start])
        if use_names:
            out.append(span.name or text[span.start : span.end])
        pos = span.end
    out.append(text[pos:])
    return "".join(out)


def _transform(text: str, mode: str) -> str:
    """Apply a normalized mode to one marker-free text span."""
    if mode == "keep":
        return text
    spans = _find_emoji_spans(text)
    if mode == "strip":
        return _rewrite(text, spans, use_names=False)
    if _emoji is None:
        _warn_no_emoji()
        return text
    return _rewrite(text, spans, use_names=True)


def _log_exotic(text: str) -> None:
    """One DEBUG log per distinct exotic token per call (deduped)."""
    seen: set[str] = set()
    for match in _EXOTIC_RE.finditer(text):
        token = match.group(0)
        if token in seen:
            continue
        seen.add(token)
        logger.debug("exotic token passes through: %s", token)


def _warn_no_emoji() -> None:
    """G13: the ``emoji`` package is unavailable — warn once per process."""
    global _warned_missing_emoji
    if _warned_missing_emoji:
        return
    _warned_missing_emoji = True
    logger.warning("the 'emoji' package could not be imported; 'describe' degrades to 'keep'")


def apply_emoji(text: str, mode: str) -> str:
    """Apply the emoji mode to ``text`` and return the transformed string.

    Marker payloads (``<|...|>``) are preserved byte-identically in every
    mode (G3); only the text between markers is transformed. ``strip``
    removes emoji (ZWJ clusters and their attached variation selectors
    included, as one unit each); ``describe`` replaces each with its
    canonical name from the ``emoji`` package; ``keep`` returns the input
    unchanged. An unknown mode value behaves as ``keep`` plus one warning
    (G13, defensive). The mode is a plain argument: this module keeps no
    state.
    """
    _log_exotic(text)
    if mode not in _MODES:
        logger.warning("unknown emoji mode %r; keeping text unchanged", mode)
        mode = "keep"
    out: list[str] = []
    pos = 0
    for marker in _MARKER_RE.finditer(text):
        if marker.start() > pos:
            out.append(_transform(text[pos : marker.start()], mode))
        out.append(text[marker.start() : marker.end()])
        pos = marker.end()
    if pos < len(text):
        out.append(_transform(text[pos:], mode))
    return "".join(out)
