"""Text normalizer for TTS input (T5).

Pure, stateless, no I/O, no logging. ``normalize`` runs per text segment after
marker extraction: T10 splits ``<|...|>`` markers before calling, so a stray
marker token simply passes through unchanged (never parsed here).

Pipeline (order matters):

1. NFC composition. Decomposed accents are composed (``e\\u0301`` -> ``é``);
   precomposed diacritics are left alone -- diacritics are NEVER
   ASCII-folded (G3).
2. ``html.unescape``: ``&amp;`` -> ``&``, ``&eacute;`` -> ``é``,
   ``&euro;`` -> ``€`` ... (single pass: ``&amp;lt;`` -> ``&lt;``).
3. Strip invisible characters: C0 controls U+0000-U+0008, U+000B, U+000C,
   U+000E-U+001F (tab, newline and CR are NOT in the set); soft hyphen
   U+00AD; zero-width U+200B/U+200C (U+200D ZWJ is PRESERVED -- it carries
   emoji clusters, G3); BOM U+FEFF; LRM/RLM U+200E/U+200F; bidi controls
   U+202A-U+202E.
4. NBSP family U+00A0/U+202F/U+2009/U+2007/U+2060 -> ASCII space.
 5. Punctuation -> ASCII: smart single/double quotes -> ``'`` / ``"``;
    single guillemets -> ``'``; en/em dash -> ``-``; ellipsis -> ``...``;
    fractions ``¼ ½ ¾ ⅓ ⅔`` -> ``1/4 1/2 3/4 1/3 2/3``; double guillemets
    with documented spacing ``«`` -> ``" `` and ``»`` -> `` "`` so a closed
    pair reads as a space-padded quoted phrase (``«x»`` -> ``" x "``); a
    run of two or more apostrophes (``I''m``) collapses to one (``I'm``).
6. Currency, positional (symbol before or after the number, output is
   ``<number> <word>``): ``$``/``€``/``£`` with an integer or decimal number
   -> ``dollars``/``euros``/``pounds``.
7. Presentation ligatures ONLY: ``ﬁ`` (U+FB01) -> ``fi``,
   ``ﬂ`` (U+FB02) -> ``fl``. Linguistic letters (``œ``, ``æ``) are not
   presentation forms and stay untouched.
8. Whitespace: runs of 2+ spaces/tabs collapse to a single space; every
   newline is preserved exactly (lines are never merged, newlines never
   stripped). Math symbols (``×``, ``²``, ``±``, ``≈``) are never remapped.
"""

from __future__ import annotations

import html
import re
import unicodedata

# C0 controls to strip: 0x00-0x08, 0x0B, 0x0C, 0x0E-0x1F.
# Tab (0x09), LF (0x0A) and CR (0x0D) are deliberately NOT in the set.
_CONTROL_CHARS = (
    [chr(c) for c in range(0x09)] + ["\x0b", "\x0c"] + [chr(c) for c in range(0x0E, 0x20)]
)

# Soft hyphen, zero-width space / non-joiner (U+200D ZWJ deliberately
# preserved for emoji clusters), BOM, LRM/RLM, bidi embedding/override.
_INVISIBLE_CHARS = [
    "\u00ad",
    "\u200b",
    "\u200c",
    "\ufeff",
    "\u200e",
    "\u200f",
    *[chr(c) for c in range(0x202A, 0x202F)],
]

STRIP_TABLE: dict[int, None] = {ord(c): None for c in _CONTROL_CHARS + _INVISIBLE_CHARS}

# NBSP family -> ASCII space.
_NBSP_FAMILY: dict[int, str] = {
    ord(c): " " for c in ("\u00a0", "\u202f", "\u2009", "\u2007", "\u2060")
}

# Punctuation -> ASCII. Guillemet spacing decision: « -> '" ' and » -> ' "'
# so «x» -> " x " (space-padded quoted phrase).
_PUNCT_TABLE: dict[int, str] = {
    0x2018: "'",  # left single quotation mark
    0x2019: "'",  # right single quotation mark
    0x201C: '"',  # left double quotation mark
    0x201D: '"',  # right double quotation mark
    0x2039: "'",  # single left guillemet
    0x203A: "'",  # single right guillemet
    0x2013: "-",  # en dash
    0x2014: "-",  # em dash
    0x2026: "...",  # horizontal ellipsis
    0x00AB: '" ',  # left-pointing double angle quotation mark
    0x00BB: ' "',  # right-pointing double angle quotation mark
    0x00BC: "1/4",  # vulgar fraction one quarter
    0x00BD: "1/2",  # vulgar fraction one half
    0x00BE: "3/4",  # vulgar fraction three quarters
    0x2153: "1/3",  # vulgar fraction one third
    0x2154: "2/3",  # vulgar fraction two thirds
}

# Presentation ligatures only; linguistic œ/æ stay untouched (G3).
_LIGATURES: dict[int, str] = {0xFB01: "fi", 0xFB02: "fl"}

# Currency symbol -> spoken word. Positional: the symbol may sit before or
# after the number; the output is always "<number> <word>".
_CURRENCY: tuple[tuple[str, str], ...] = (("$", "dollars"), ("€", "euros"), ("£", "pounds"))
_NUMBER = r"\d+(?:\.\d+)?"
_SPACE_RUN = re.compile(r"[ \t]{2,}")
# A doubled contraction apostrophe (I''m) is an artifact: collapse it.
_DOUBLE_APOSTROPHE = re.compile(r"'{2,}")


def _expand_currency(text: str) -> str:
    """Map ``$5`` / ``5€`` / ``£5`` / ``5£`` ... to ``5 dollars`` etc."""
    for symbol, word in _CURRENCY:
        esc = re.escape(symbol)
        text = re.sub(rf"{esc}({_NUMBER})", rf"\1 {word}", text)
        text = re.sub(rf"({_NUMBER}){esc}", rf"\1 {word}", text)
    return text


def normalize(text: str) -> str:
    """Normalize raw text for TTS synthesis.

    Pure and stateless: no I/O, no logging, no marker parsing. See the module
    docstring for the full pipeline and the G3 invariants (diacritics, ZWJ
    and math symbols are never folded, stripped or remapped).
    """
    text = unicodedata.normalize("NFC", text)
    text = html.unescape(text)
    text = text.translate(STRIP_TABLE)
    text = text.translate(_NBSP_FAMILY)
    text = text.translate(_PUNCT_TABLE)
    text = _DOUBLE_APOSTROPHE.sub("'", text)
    text = _expand_currency(text)
    text = text.translate(_LIGATURES)
    return _SPACE_RUN.sub(" ", text)
