# Research: danneauxs `preprocessing/` vs current `generate_stream.py`

Comparison target: https://github.com/danneauxs/Pocket-TTS-Spokenword/tree/main/pocket_tts/preprocessing
(verified against source fetched 2026-08-25 from `main`).

## 1. `text_normalizer.py` — ADOPT (high value, low risk)
`normalize_unicode_punctuation_preserve_newlines(text)` maps smart quotes, en/em dashes,
ellipsis, fractions (½→1/2), currency (€→euro), arrows, ligatures, guillemets, etc. to ASCII.
Prevents mispronunciation ("I'd"→"ID" is actually a contraction issue; the normalizer fixes
"he's"→"he's" but with smart apostrophes, and "–"→"-" so tokenization is stable).
**Decision:** vendor as `preprocessing/text_normalizer.py`. Use the `preserve_newlines` variant so
`\n` structure (needed for paragraph chunking + style-marker reset) is untouched.

## 2. `structure_detector.segment_sentences` — ADOPT approach, KEEP our abbreviation fix
danneauxs splits on `[.!?]+` keeping delimiters, **protects `[Xs]` markers** (replaces `.` with `§`
inside brackets), fixes orphaned closing quotes (appends `"` to previous sentence), and segments
**per paragraph** so sentences never span `\n\n`. It does NOT avoid splitting after "Mr."/"Dr."
**Decision:** vendor a `preprocessing/segmentation.py` implementing this approach, but ALSO retain and
extend our existing `_ABBREVIATIONS` guard (a genuine improvement OVER danneauxs) so "Mr. Smith"
is not split. Also handle decimals ("3.14") and our `<|pause|>` tokens (protect them like `[Xs]`).

## 3. `chunker.py` (`SmartChunker`) — ADOPT (word-count, modes, paragraph respect)
Two modes:
- `sentence`: one chunk per sentence (no merge, no limit) — good for max prosody control.
- `paragraph`: accumulate sentences up to `max_words`, break at paragraph boundaries.
Chunking is **word-count based** and **respects `\n\n`** (paragraph breaks), unlike our current
char-count batching that ignores newlines.
**Decision:** vendor `preprocessing/chunker.py` with both modes; default to `paragraph` mode with a
configurable `max_words` (≈50–80) to mirror the "batch short segments" intent but keep paragraph
integrity. Expose `mode` + `max_words` as CLI flags.

## 4. `contraction_expander.py` — ADOPT as EN-ONLY opt-in
Expands ~100 English contractions ("I'd"→"i would", "don't"→"do not") to stop "ID"/"don t"
mispronunciations. It is **English-specific** and could harm FR/DE/ES/etc.
**Decision:** vendor `preprocessing/contraction_expander.py`; enable ONLY when `language` is English
and only behind an explicit `--expand-contractions` flag (default OFF) to avoid regressions in other
languages.

## 5. `pause_injector.py` — DO NOT adopt `[Xs]`; keep `<|pause:MS|>` (user decision)
User chose to keep `<|pause(:ms)?|>` (default 250 ms). We will NOT parse `[Xs]`.
**Optional enhancement (flagged, default OFF):** adopt the *concept* of punctuation-based auto-pause
injection (insert `<|pause:N|>` after `. ! ? ; :` with configurable per-punctuation durations) since
it improves naturalness. Off by default to keep behavior predictable.

## 6. EXPLICITLY OUT OF SCOPE (do not vendor)
- `emotion_analyzer.py` (DistilRoBERTa), `parameter_mapper.py` (emotion→TTS params), emotion fields
  in `schema.py` — heavy ML feature not requested.
- `structure_detector` chapter/book/part detection + GUI + m4b + ASR quality control.
- (Chapter detection for chapter-break pauses is a possible future enhancement; parked in ROADMAP.)

## Net adoption matrix for v2
| Module | Source | Status |
|---|---|---|
| text_normalizer | danneauxs | adopt (preserve_newlines) |
| segmentation | hybrid (danneauxs approach + our abbrev guard) | adopt |
| chunker | danneauxs SmartChunker | adopt (word-count, modes) |
| contraction_expander | danneauxs | adopt, EN-only, opt-in |
| pause parsing | current `<|pause:MS|>` | keep |
| emotion/structure-ML/GUI/m4b/ASR | danneauxs | out of scope |
