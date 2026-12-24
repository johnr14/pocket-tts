"""Per-language contraction and acronym expansion (T8, G4-safe).

``expand`` is a pure, stateless function: the on/off gate
(``--expand-contractions`` / ``<|expansion:on|off|>``) is owned by the
marker scanner / pipeline (T7/T10) and arrives here as the plain
``enabled`` argument. When ``enabled`` is ``False`` (the default) the
input string is returned unchanged with no processing at all.

Each language has at most one map of literal source tokens to spoken
expansions. Maps are explicit module-level dicts (data, not regex soup)
so a later task can extend them. Matching is word-boundary safe and
case-sensitive: a token is rewritten only when it is a complete,
standalone word — a maximal run of word characters and apostrophes,
plus a single trailing period for abbreviations — so ``M.`` never
matches inside a longer word, and French elisions (``j'ai``,
``l'homme``, ``d'Orsay``) are never touched (G4/D13).

Languages: ``en`` carries the full contraction set (including doubles
such as ``couldn't've`` and informal forms); ``fr`` carries
acronyms/abbreviations only (elision reversion is deliberately absent);
``it`` and ``pt`` carry empty map slots (hooks); ``de`` and ``es`` have
no map (their fused forms are out of scope). Unknown languages and
languages with no map leave the input unchanged.
"""

from __future__ import annotations

import re

# pocket-tts language names (short codes and full names from the 3.0.2
# ``load_model`` docstring list) -> short expansion code.
_LANGUAGE_TO_CODE: dict[str, str] = {
    "en": "en",
    "english": "en",
    "english_2026-01": "en",
    "english_2026-04": "en",
    "english_2026-04_24l": "en",
    "fr": "fr",
    "french": "fr",
    "french_24l": "fr",
    "it": "it",
    "italian": "it",
    "pt": "pt",
    "portuguese": "pt",
    "de": "de",
    "german": "de",
    "german_24l": "de",
    "es": "es",
    "spanish": "es",
    "spanish_24l": "es",
}

# Per-language maps: short code -> {source token -> spoken expansion}.
# Keys are matched case-sensitively as standalone tokens (module
# docstring). ``it``/``pt`` are empty hooks for later tasks; ``de``/``es``
# are absent on purpose (fused forms out of scope).
_CONTRACTIONS: dict[str, dict[str, str]] = {
    "en": {
        "I'm": "I am",
        "i'm": "i am",
        "I've": "I have",
        "i've": "i have",
        "I'll": "I will",
        "i'll": "i will",
        "I'd": "I would",
        "i'd": "i would",
        "you're": "you are",
        "you've": "you have",
        "you'll": "you will",
        "you'd": "you would",
        "he's": "he is",
        "he'll": "he will",
        "he'd": "he would",
        "she's": "she is",
        "she'll": "she will",
        "she'd": "she would",
        "it's": "it is",
        "it'll": "it will",
        "it'd": "it would",
        "we're": "we are",
        "we've": "we have",
        "we'll": "we will",
        "we'd": "we would",
        "they're": "they are",
        "they've": "they have",
        "they'll": "they will",
        "they'd": "they would",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "can't": "cannot",
        "won't": "will not",
        "wouldn't": "would not",
        "couldn't": "could not",
        "shouldn't": "should not",
        "mightn't": "might not",
        "mustn't": "must not",
        "shan't": "shall not",
        # Doubles.
        "couldn't've": "could not have",
        "can't've": "cannot have",
        "mustn't've": "must not have",
        "needn't've": "need not have",
        "wouldn't've": "would not have",
        "shouldn't've": "should not have",
        "mightn't've": "might not have",
        # have/had single contractions.
        "would've": "would have",
        "could've": "could have",
        "should've": "should have",
        "might've": "might have",
        "must've": "must have",
        "may've": "may have",
        "shall've": "shall have",
        # Interrogative / demonstrative.
        "that's": "that is",
        "there's": "there is",
        "what's": "what is",
        "where's": "where is",
        "when's": "when is",
        "who's": "who is",
        "how's": "how is",
        "which's": "which is",
        # Informal.
        "gonna": "going to",
        "wanna": "want to",
        "gotta": "got to",
        "'em": "them",
        "ma'am": "madam",
    },
    "fr": {
        "M.": "Monsieur",
        "Mme": "Madame",
        "Mlle": "Mademoiselle",
        "Dr": "Docteur",
        "etc.": "et cetera",
        "av.": "avenue",
    },
    # IT / PT: map slots only (the "hook" the plan asks for). Filled by a
    # later task with confident expansions; empty means pass-through.
    "it": {},
    "pt": {},
}

# ``\w`` is Unicode-aware. The apostrophe is ASCII U+0027: T5 normalizes
# smart quotes to it before expansion runs in the pipeline.
_GUARD_WORD_APOSTROPHE = r"[\w']"
_GUARD_WORD_PERIOD = r"[\w.]"


def _pattern_for(keys: list[str]) -> re.Pattern[str]:
    """Build one combined, longest-first alternation matching any key as
    a standalone, case-sensitive token. Keys with a trailing period keep
    it as part of the token but must not be followed by a word character
    (``M.onsieur`` is one longer word, not an acronym); other keys must
    not be preceded or followed by a word character or an apostrophe."""
    alternatives: list[str] = []
    for key in sorted(keys, key=len, reverse=True):
        escaped = re.escape(key)
        if key.endswith("."):
            alternatives.append(f"(?<!{_GUARD_WORD_PERIOD}){escaped}(?![\\w])")
        else:
            alternatives.append(f"(?<!{_GUARD_WORD_APOSTROPHE}){escaped}(?![\\w'])")
    return re.compile("|".join(alternatives))


# Pre-compiled combined pattern per language that has a non-empty map.
_PATTERNS: dict[str, re.Pattern[str]] = {
    code: _pattern_for(list(entry)) for code, entry in _CONTRACTIONS.items() if entry
}


def expand(text: str, language: str, enabled: bool = False) -> str:
    """Expand contractions/acronyms in ``text`` for ``language``.

    ``language`` may be a short code (``en``, ``fr``, ``it``, ``pt``,
    ``de``, ``es``) or a pocket-tts full name (``english``,
    ``french_24l``, ``italian``, ``portuguese``, …); it is resolved to a
    short code once, and only that language's map is applied. Unknown
    languages and languages with no map (``de``, ``es``) return the input
    unchanged. ``enabled`` is the expansion gate; when ``False`` (the
    default) the input string is returned unchanged with no processing.
    Replacements are word-boundary safe, case-sensitive, and idempotent;
    French elisions are never reverted (G4).
    """
    if not enabled:
        return text
    code = _LANGUAGE_TO_CODE.get(language.lower())
    if code is None:
        return text
    entry = _CONTRACTIONS.get(code)
    if not entry:
        return text
    pattern = _PATTERNS.get(code)
    if pattern is None:
        return text
    return pattern.sub(lambda m: entry[m.group(0)], text)
