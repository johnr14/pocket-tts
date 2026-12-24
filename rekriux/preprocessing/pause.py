"""``<|pause|>`` / ``<|pause:MS|>`` value parsing (T10, G10).

The marker scanner recognizes the ``pause`` tag but deliberately passes it
through as literal text inside ``TextEvent``s (no ``MarkerEvent``); this
module owns the value semantics:

* ``None`` (a bare ``<|pause|>``) or an empty / whitespace-only value
  -> ``DEFAULT_PAUSE_MS`` (250 ms),
* a non-negative integer literal -> that many milliseconds,
* a negative integer literal -> 0 (clamped, silently),
* anything else (floats like ``"3.5"``, words) -> ``DEFAULT_PAUSE_MS``
  plus one warning per distinct bad value per process (G13-style
  warn-once; the house pattern shared with ``markers._warned_unknown``).

``ellipsis_to_pause`` runs the other direction: before marker scanning it
maps ellipses in raw text onto the pause marker, so they become real
``<|pause|>`` runs downstream. A run of ``…`` (U+2026, any length) and a
run of 2+ ASCII dots become ``" <|pause|> "``; single dots (decimals,
versions, abbreviations) stay literal; well-formed ``<|…|>`` marker spans
are re-joined verbatim, so a marker payload (e.g. ``<|voice:x..y|>``) is
never rewritten.

This module is import-light: standard library only.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

#: Milliseconds of silence a bare ``<|pause|>`` (or a bad value) means.
DEFAULT_PAUSE_MS: int = 250

#: An ellipsis: a run of ``…`` (U+2026) or 2+ consecutive ASCII dots.
_ELLIPSIS_RE = re.compile(r"\u2026+|\.{2,}")
#: A well-formed marker span: a documented mirror of ``markers._MARKER_RE``
#: (payload = any run of non-``|`` characters; markers never nest, G1).
#: ``ellipsis_to_pause`` re-joins matches verbatim so a payload's dots are
#: never rewritten; the mirror is deliberate — importing
#: ``preprocessing.markers`` would break this module's stdlib-only import
#: set (that module pulls in the model cache).
_MARKER_SPAN_RE = re.compile(r"<\|[^|]*\|>")

_warned_bad_pause: set[str] = set()


def _warn_bad_pause(value: str) -> None:
    """G10: warn at most once per process per distinct bad pause value."""
    if value not in _warned_bad_pause:
        _warned_bad_pause.add(value)
        logger.warning(
            "pause value %r is not a non-negative integer; using default %d ms",
            value,
            DEFAULT_PAUSE_MS,
        )


def parse_pause_ms(value: str | None) -> int:
    """Parse a ``<|pause:VALUE|>`` payload (``None`` for a bare marker).

    Returns an ``int >= 0`` safe for ``Run("pause", …, ms=…)``; see the
    module docstring for the full mapping (default 250, negative clamps
    to 0, non-numeric defaults with a warn-once warning).
    """
    if value is None:
        return DEFAULT_PAUSE_MS
    stripped = value.strip()
    if not stripped:
        return DEFAULT_PAUSE_MS
    try:
        ms = int(stripped)
    except ValueError:
        _warn_bad_pause(stripped)
        return DEFAULT_PAUSE_MS
    return max(ms, 0)


def ellipsis_to_pause(text: str) -> str:
    """Map ellipses in ``text`` onto ``<|pause|>`` markers (pre-scan).

    A run of ``…`` (U+2026) or 2+ ASCII dots becomes ``" <|pause|> "``;
    single dots (decimals, versions, abbreviations) are untouched, and
    well-formed ``<|…|>`` marker spans are re-joined verbatim (their
    payloads are never rewritten). The result is meant to feed
    ``markers.scan_markers`` next, where the injected marker is split into
    a pause run by the pipeline.
    """
    out: list[str] = []
    pos = 0
    for match in _MARKER_SPAN_RE.finditer(text):
        out.append(_ELLIPSIS_RE.sub(" <|pause|> ", text[pos : match.start()]))
        out.append(match.group(0))
        pos = match.end()
    out.append(_ELLIPSIS_RE.sub(" <|pause|> ", text[pos:]))
    return "".join(out)
