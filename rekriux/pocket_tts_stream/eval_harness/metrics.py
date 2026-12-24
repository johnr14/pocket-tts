"""WER/CER metric core for the eval harness (plan: wer-validation, todo 3).

``score(reference, hypothesis, lang)`` compares a reference passage with an
ASR transcript under identical text processing on both sides, in a fixed
order:

1. ``normalize_text`` — lowercase, ``&`` -> " and ", contraction expansion,
   leftover-apostrophe stripping, punctuation removal (keeps ``$ % :`` for
   the number pass and unicode letters for FR/CJK), whitespace collapse.
   Fillers are NOT removed: an inserted "uh" is a real insertion error.
2. ``canonicalize_numbers`` — spoken-form canonicalization to a digit
   canonical form: ``$5`` -> "5 dollars", ``50%`` -> "50 percent",
   ``3:30``/``3.30pm`` -> "3 30 pm" (dot separators split in normalize,
   glued am/pm detached), number words 0-59 -> digits ("twenty three" ->
   "23"), en-GB/en-US spelling + unit abbreviations collapsed
   ("metres"/"km"/"harbour" -> "meters"/"kilometers"/"harbor").
3. jiwer alignment — word-level chunks for WER languages, character-level
   chunks for CJK (zh/ja/ko/th); chunks classify mispronounced (S), missing
   (D) and extra (I) units.

jiwer is a lazy import (eval extra); scoring without it raises an
``ImportError`` naming the install command so callers can warn-and-skip.
``phrase_recall`` probes each diagnostic phrase from ``corpus.py`` (defensive
import: an empty registry if that module is absent) as a token-boundary
substring of the processed hypothesis.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

# Defensive import: corpus.py is a Wave-1 parallel deliverable (todo 2) and
# must never import this module (no circular import). Until it exists the
# registry is empty and phrase_recall is {}; no corpus content is vendored
# here.
try:
    from pocket_tts_stream.eval_harness.corpus import DIAGNOSTIC_PHRASES
except ImportError:
    DIAGNOSTIC_PHRASES: list[str] = []

# Unambiguous contractions only; a possessive 's ("cat's") is left for the
# apostrophe strip (cat's -> cats) — identical on both sides.
_CONTRACTION_WORDS = {
    "won't": "will not",
    "can't": "can not",
    "shan't": "shall not",
    "let's": "let us",
    "it's": "it is",
    "that's": "that is",
    "what's": "what is",
    "there's": "there is",
    "here's": "here is",
    "he's": "he is",
    "she's": "she is",
    "who's": "who is",
    "how's": "how is",
}
_CONTRACTION_PATTERNS = (
    (re.compile(r"n't\b"), " not"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'m\b"), " am"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'d\b"), " would"),
)

# Punctuation strip keeps $ % : (canonicalization inputs) and \w (unicode
# letters/digits — French accents and CJK chars must survive).
_PUNCT_RE = re.compile(r"[^\w\s$%:]")

_CURRENCY_RE = re.compile(r"\$\s*(\d+)")
_PERCENT_RE = re.compile(r"(\d+)\s*%")
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")

# A dot between digits is a spoken time separator as Whisper emits it
# ("3.30pm", "3.30 p.m."): split it in normalize_text BEFORE the
# punctuation strip, which would otherwise glue it to "330" and lose the
# boundary. Colons survive the strip, so the ":" half stays here in
# canonicalize_numbers via _TIME_RE. (A true decimal like "3.5" also
# splits — accepted: reference passages carry times, not decimals.)
_TIME_DOT_SEP_RE = re.compile(r"(\d)[.](\d)")
# "3 30pm" -> "3 30 pm" (Whisper glues am/pm onto the minutes).
_AMPM_DETACH_RE = re.compile(r"(\d)(am|pm)\b")
# "p m" -> "pm" ("p.m." loses its dots in the punctuation strip and lands
# spaced; same for "a m" -> "am").
_AMPM_SPACED_RE = re.compile(r"\b([ap]) m\b")

# Digit ordinals fold to bare digits ("6th" -> "6", "21st" -> "21"). DIGIT
# FORMS ONLY (owner decision 13b = B): word ordinals (sixth/second/two) stay
# words so the corpus's deliberate "sixth" fricative trap keeps hyp "six"
# distinguishable and the two/second->2 keyword collapse is avoided. The
# ~7x sixth/6th phantom share seen in the erased 78-log tree is judged
# negligible in exchange. Any newly surfaced phantom pair is recorded as a
# follow-up by the T8 census over the regenerated 128 logs, never silently
# added mid-gate.
_DIGIT_ORDINAL_RE = re.compile(r"\b(\d+)(st|nd|rd|th)\b")

# en-GB/en-US spelling + unit abbreviations collapsed to one US form, so a
# transcription spelling choice is never scored as a mispronunciation
# ("metres"->"meters", "kilometres"->"km", "harbor"->"harbour" all score 0).
# Grammatical number collapses too ("1 kilometre" and "1 km" score the
# same) — the harness rates intelligibility, not grammar. Extend here when
# new false-penalty pairs surface in eval logs; keep it to observed pairs.
_SPELLING_UNIT_CANONICAL = {
    "metre": "meters",
    "metres": "meters",
    "meter": "meters",
    "meters": "meters",
    "kilometre": "kilometers",
    "kilometres": "kilometers",
    "kilometer": "kilometers",
    "kilometers": "kilometers",
    "km": "kilometers",
    "harbour": "harbor",
    "harbor": "harbor",
    # Observed-only convention: "neighbourhood" goes in because the eval_out
    # logs showed the en-GB/en-US spelling split 39x on this one word (ref
    # "neighbourhood watch" vs hyp "neighborhood watch" scored as a
    # substitution). Owner decision 13b: only pairs actually observed in the
    # erased 78-log tree enter the table — no speculative additions.
    "neighbourhood": "neighborhood",
    "neighborhood": "neighborhood",
}

# Spoken numbers 0-59: units, teens, and tens; "twenty three" -> 23.
_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
}

_CER_LANGUAGES = {"zh", "ja", "ko", "th"}
_LANGUAGE_ALIASES = {
    "chinese": "zh",
    "mandarin": "zh",
    "japanese": "ja",
    "korean": "ko",
    "thai": "th",
}

# Navigation keywords from the default passage's direction-giving traps; a
# miss on any of these REVIEWs even at near-zero WER (draft decision 3).
# Keys stay in original form; matching runs through _keyword_needle.
NAV_KEYWORDS = [
    "300",
    "right",
    "street",
    "straight",
    "two",
    "second",
    "exit",
    "roundabout",
    "left",
    "sixth",
    "turn",
]

# Content word = processed word not in stopwords, so the fallback drop branch
# ignores function-word noise (a transcript keeping only "and the" is not
# evidence the sentence survived). ~30 common English function words.
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "of",
        "at",
        "by",
        "for",
        "with",
        "about",
        "to",
        "from",
        "in",
        "on",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "i",
        "you",
        "he",
        "she",
        "we",
        "they",
        "as",
        "so",
        "not",
        "no",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "will",
        "would",
        "can",
        "could",
        "my",
        "your",
        "me",
        "him",
        "her",
        "us",
        "them",
    ]
)

# A sentence is dropped when >= this fraction of its processed words lie in
# delete spans (tolerates edge survivors like a leading "and").
DROP_OVERLAP = 0.8
# Minimum processed words before a sentence can fire EITHER drop branch —
# avoids abbreviation-split false positives ("Meet Mr. Smith today.").
MIN_SENTENCE_WORDS = 3
# Same processed word repeated this many times consecutively in the
# transcript where the reference has one occurrence = stutter.
STUTTER_REPEAT = 3

# Word ordinals used by the nav keywords, for the keyword needle's digit form
# ONLY (process_text leaves word ordinals unfolded — owner decision 13b = B;
# T4's later digit-ordinal folds cover "6th"-style tokens, not these words).
_KEYWORD_ORDINAL_DIGITS = {"second": "2", "sixth": "6"}
# Ordinal suffixes an ASR digit emission may carry ("6th" for "sixth").
_ORDINAL_SUFFIXES = ("th", "st", "nd", "rd")


@dataclass
class Score:
    """Round-trip score for one sample (stable field contract for the runner).

    ``wer``/``cer`` are fractions in 0..1 (the runner formats them as %).
    The S/D/I taxonomy comes from word chunks for WER languages and from
    character chunks for CJK languages; both rates are always computed.
    """

    wer: float
    cer: float
    mispronounced: list[tuple[str, str]]
    missing: list[str]
    extra: list[str]
    phrase_recall: dict[str, bool]
    # Delete spans as ref-word indices, end-exclusive (word path only).
    deleted_spans: list[tuple[int, int]] = field(default_factory=list)
    # Original-text sentences flagged as dropped (English path only).
    dropped_sentences: list[str] = field(default_factory=list)
    # Navigation-keyword recall; keywords absent from the reference are
    # OMITTED (not False) so custom passages do not universally REVIEW.
    keyword_recall: dict[str, bool] = field(default_factory=dict)
    # Processed words repeated STUTTER_REPEAT+ times consecutively in the
    # transcript where the reference has one occurrence.
    stutter: list[str] = field(default_factory=list)


def normalize_text(text: str) -> str:
    """Lowercase, expand contractions, strip punctuation (keeps ``$ % :``)."""
    text = text.lower().replace("\u2019", "'")
    text = re.sub(r"\s*&\s*", " and ", text)
    for word, expansion in _CONTRACTION_WORDS.items():
        text = re.sub(rf"\b{re.escape(word)}\b", expansion, text)
    for pattern, expansion in _CONTRACTION_PATTERNS:
        text = pattern.sub(expansion, text)
    text = _TIME_DOT_SEP_RE.sub(r"\1 \2", text)
    text = text.replace("'", "")
    text = _PUNCT_RE.sub(" ", text)
    return " ".join(text.split())


def canonicalize_numbers(text: str) -> str:
    """Canonicalize spoken forms to digits: ``$5``/``50%``/``3:30``/words 0-59."""
    text = _CURRENCY_RE.sub(r"\1 dollars", text)
    text = _PERCENT_RE.sub(r"\1 percent", text)
    text = _TIME_RE.sub(r"\1 \2", text)
    text = _AMPM_DETACH_RE.sub(r"\1 \2", text)
    text = _AMPM_SPACED_RE.sub(r"\1m", text)
    text = _DIGIT_ORDINAL_RE.sub(r"\1", text)
    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] in _NUMBER_WORDS:
            total = _NUMBER_WORDS[tokens[i]]
            i += 1
            # "hundred" multiplier: "three hundred" -> 300, "one hundred
            # twenty three" -> 123. A bare "hundred" with no preceding
            # number word never enters this branch and passes through
            # unchanged ("a hundred" stays "a hundred") — the eval_out logs
            # showed hundred-scale refs losing S+I errors to the 0-59-only
            # table (ref "300" vs hyp "three hundred" scored as a
            # substitution + insertion pair).
            if i < len(tokens) and tokens[i] == "hundred":
                total *= 100
                i += 1
            while i < len(tokens):
                unit = _NUMBER_WORDS.get(tokens[i])
                if unit is None:
                    break
                if total < 100 and (unit >= 10 or total < 20):
                    break
                total += unit
                i += 1
            out.append(str(total))
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(_SPELLING_UNIT_CANONICAL.get(tok, tok) for tok in out)


def process_text(text: str) -> str:
    """The full both-sides pipeline: normalize, then number canonicalization."""
    return canonicalize_numbers(normalize_text(text))


def _split_sentences(text: str) -> list[str]:
    """Split on ``.?!;`` keeping the original sentence texts (punctuation in)."""
    return [s for s in re.split(r"(?<=[.?!;])\s+", text) if s.strip()]


def _keyword_needle(keyword: str) -> set[str]:
    """Needle forms for a keyword: the word itself plus its digit forms.

    Post-canonicalization ``two``->``2`` would never HIT on the raw string,
    and an ASR ``6th``/``6`` emission must not false-MISS a real ``sixth``.
    Word ordinals stay unfolded in process_text (owner decision 13b = B), so
    ``process_text("sixth") == "sixth"`` and the digit forms come from the
    number-word / ordinal tables, bare and ordinal-suffixed (``6th``
    canonicalizes to ``6`` via the digit-ordinal pass).
    """
    forms = {keyword, process_text(keyword)}
    digit = _NUMBER_WORDS.get(keyword)
    if digit is None:
        digit_text = _KEYWORD_ORDINAL_DIGITS.get(keyword)
    else:
        digit_text = str(digit)
    if digit_text:
        forms.update(process_text(digit_text + suffix) for suffix in _ORDINAL_SUFFIXES)
        forms.add(process_text(digit_text))
    return forms


def is_cer_language(lang: str | None) -> bool:
    """True for the CJK character-error-rate languages (zh/ja/ko/th)."""
    if not lang:
        return False
    code = lang.strip().lower().replace("-", "_").split("_")[0]
    return _LANGUAGE_ALIASES.get(code, code) in _CER_LANGUAGES


def _load_jiwer():
    try:
        import jiwer
    except ImportError as exc:
        raise ImportError(
            "the optional package 'jiwer' could not be imported (missing or a "
            "broken install; install the eval extra: uv sync --extra eval)"
        ) from exc
    return jiwer


def _find_dropped(
    ref_words: list[str],
    sentences: list[str],
    delete_spans: list[tuple[int, int]],
    hyp_counter: Counter[str],
) -> list[str]:
    """Flag dropped sentences by span overlap or content-word absence.

    A sentence (>= MIN_SENTENCE_WORDS processed words) is dropped when EITHER
    (a) >= DROP_OVERLAP of its processed words lie in delete spans, OR
    (b) >= DROP_OVERLAP of its content words (non-stopwords) are absent from
    the hyp word multiset (jiwer can mask deletes as substitutions in noisy
    transcripts). Multiset consumption is greedy left-to-right so a repeated
    sentence with a single transcript occurrence flags on its second copy.
    """

    def _in_spans(idx: int) -> bool:
        return any(start <= idx < end for start, end in delete_spans)

    dropped: list[str] = []
    consumed = Counter(hyp_counter)  # greedy consumption copy
    cursor = 0  # sentences tile ref_words in order; the cursor locates each
    for sentence in sentences:
        words = process_text(sentence).split()
        end = cursor + len(words)
        if len(words) < MIN_SENTENCE_WORDS:
            cursor = end
            continue
        in_span = sum(1 for offset, w in enumerate(words, start=cursor) if _in_spans(offset))
        overlap = in_span / len(words)
        content = [w for w in words if w not in _STOPWORDS]
        absent = sum(1 for w in content if consumed[w] == 0)
        content_ratio = absent / len(content) if content else 0.0
        if overlap >= DROP_OVERLAP or content_ratio >= DROP_OVERLAP:
            dropped.append(sentence)
            for w in words:
                consumed[w] = max(0, consumed[w] - 1)  # never negative
        cursor = end
    return dropped


def _find_stutter(
    ref_words: list[str], hyp_words: list[str], insert_chunks: list[tuple[int, int]]
) -> list[str]:
    """Words repeated STUTTER_REPEAT+ times consecutively in hyp where ref has 1.

    The run is scanned over the whole hyp stream (jiwer aligns one copy as a
    match, so an insert-chunk-only scan would see a shorter run), but it must
    overlap an insert chunk: the repetition is insertion-sourced, while a
    reference-side repeat is legitimate speech.
    """
    inserted = {idx for start, end in insert_chunks for idx in range(start, end)}
    stutters: list[str] = []
    i = 0
    while i < len(hyp_words):
        j = i
        while j < len(hyp_words) and hyp_words[j] == hyp_words[i]:
            j += 1
        if (
            j - i >= STUTTER_REPEAT
            and ref_words.count(hyp_words[i]) <= 1
            and any(k in inserted for k in range(i, j))
        ):
            stutters.append(hyp_words[i])
        i = j
    return stutters


def _score_units(
    ref_text: str, ref_units: list[str], hyp_text: str, hyp_units: list[str], char_level: bool
) -> tuple[
    float, list[tuple[str, str]], list[str], list[str], list[tuple[int, int]], list[tuple[int, int]]
]:
    """jiwer rate + S/D/I taxonomy over one unit stream (guarded empty edges).

    Returns the rate, substitutions, deletions, insertions, delete spans and
    insert chunks — all as unit indices, end-exclusive. Delete spans index
    ``ref_units`` (word path only; the char path's spans are ignored by the
    caller), insert chunks index ``hyp_units``.
    """
    if not ref_units and not hyp_units:
        return 0.0, [], [], [], [], []
    if not ref_units:
        # jiwer's rate is unbounded here (edits / 0); report the bounded 1.0.
        return 1.0, [], [], list(hyp_units), [], [(0, len(hyp_units))]
    if not hyp_units:
        # jiwer agrees (rate 1.0, one delete chunk) but stay jiwer-independent.
        # Full-range delete span so deleted_spans stays consistent when every
        # word is missing.
        return 1.0, [], list(ref_units), [], [(0, len(ref_units))], []
    jiwer = _load_jiwer()
    if char_level:
        out = jiwer.process_characters(ref_text, hyp_text)
        rate = out.cer
    else:
        out = jiwer.process_words(ref_text, hyp_text)
        rate = out.wer
    # Single-string input -> exactly one inner alignment list; chunk indices
    # are end-exclusive and index ref_units / hyp_units 1:1.
    mispronounced: list[tuple[str, str]] = []
    missing: list[str] = []
    extra: list[str] = []
    delete_spans: list[tuple[int, int]] = []
    insert_chunks: list[tuple[int, int]] = []
    for chunk in out.alignments[0]:
        if chunk.type == "substitute":
            mispronounced.extend(
                zip(
                    ref_units[chunk.ref_start_idx : chunk.ref_end_idx],
                    hyp_units[chunk.hyp_start_idx : chunk.hyp_end_idx],
                )
            )
        elif chunk.type == "delete":
            missing.extend(ref_units[chunk.ref_start_idx : chunk.ref_end_idx])
            delete_spans.append((chunk.ref_start_idx, chunk.ref_end_idx))
        elif chunk.type == "insert":
            extra.extend(hyp_units[chunk.hyp_start_idx : chunk.hyp_end_idx])
            insert_chunks.append((chunk.hyp_start_idx, chunk.hyp_end_idx))
    return float(rate), mispronounced, missing, extra, delete_spans, insert_chunks


def score(reference: str, hypothesis: str, lang: str | None) -> Score:
    """Score a transcript against a reference for one language.

    Both sides run through the same normalize -> canonicalize pipeline, then
    jiwer aligns words (WER languages) and characters (always, for the CER
    rate). The S/D/I taxonomy follows the language's primary path: word
    chunks for WER languages, character chunks for CJK (zh/ja/ko/th).
    """
    ref_processed = process_text(reference)
    hyp_processed = process_text(hypothesis)
    ref_words = ref_processed.split()
    hyp_words = hyp_processed.split()
    wer, w_sub, w_del, w_ins, w_del_spans, w_ins_chunks = _score_units(
        ref_processed, ref_words, hyp_processed, hyp_words, char_level=False
    )
    cer, c_sub, c_del, c_ins, _, _ = _score_units(
        ref_processed, list(ref_processed), hyp_processed, list(hyp_processed), char_level=True
    )
    if is_cer_language(lang):
        mispronounced, missing, extra = c_sub, c_del, c_ins
    else:
        mispronounced, missing, extra = w_sub, w_del, w_ins
    # Count-based recall with token-boundary padding (so "turn lefty" cannot
    # fake a hit for "turn left"): a phrase occurring Nx in the reference
    # needs Nx occurrences in the transcript. A single-occurrence phrase
    # behaves like the old substring probe; a dropped repeat scores MISS
    # instead of hiding behind its surviving twin. Phrases absent from the
    # reference (custom --text-file) still need one occurrence.
    padded_ref = f" {ref_processed} "
    padded_hyp = f" {hyp_processed} "
    phrase_recall = {}
    for phrase in DIAGNOSTIC_PHRASES:
        needle = f" {process_text(phrase)} "
        expected = max(1, padded_ref.count(needle))
        phrase_recall[phrase] = padded_hyp.count(needle) >= expected
    # Sentence-drop detection is English-path only: the word-sentence model
    # does not transfer to CJK character alignment (CER path).
    if is_cer_language(lang):
        dropped_sentences: list[str] = []
    else:
        dropped_sentences = _find_dropped(
            ref_words, _split_sentences(reference), w_del_spans, Counter(hyp_words)
        )
    # Keyword recall: canonicalization-first (order pinned), reference-gated
    # (absent keywords omitted — custom passages must not universally
    # REVIEW), two-form needles ({word, digit-form}) so an ASR digit
    # emission never false-MISSes a real word.
    keyword_recall = {}
    for keyword in NAV_KEYWORDS:
        forms = _keyword_needle(keyword)
        if not any(form in ref_words for form in forms):
            continue
        keyword_recall[keyword] = any(f" {form} " in padded_hyp for form in forms)
    stutter = _find_stutter(ref_words, hyp_words, w_ins_chunks)
    return Score(
        wer=wer,
        cer=cer,
        mispronounced=mispronounced,
        missing=missing,
        extra=extra,
        phrase_recall=phrase_recall,
        deleted_spans=w_del_spans,
        dropped_sentences=dropped_sentences,
        keyword_recall=keyword_recall,
        stutter=stutter,
    )
