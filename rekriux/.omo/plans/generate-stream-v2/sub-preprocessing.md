# sub-preprocessing — preprocessing package

Context: A `preprocessing/` package turns raw user text into pocket-tts-ready chunks. It performs
normalization, emoji handling, marker parsing (`<|voice|>`/`<|style|>`/`<|lang|>`/`<|pause|>`/`<|rescan|>`
+ control tags `<|set_emoji:...|>`/`<|expansion:...|>`/`<|normalizer:...|>`/`<|numbers:...|>`),
acronym/abbreviation expansion (FR), contraction expansion (EN), and sentence/paragraph chunking.
It is language-parameterized and emits a list of `Run` segments.

**Note on module naming**: design.md §1 lists `text_normalizer.py`, `segmentation.py`, `voice_style.py`,
etc. The sub-plan consolidates these into `normalizer.py`, `markers.py`, `pipeline.py`. The sub-plan
file names are authoritative; design.md §1 is legacy naming.

Deliverables: `preprocessing/normalizer.py`, `emoji.py`, `markers.py`, `expand.py`, `pipeline.py`.

## Waves
### Wave 2 — preprocessing
- [ ] 5. `normalizer.py` (R1): NFC + `html.unescape`; strip control/zero-width U+200B/U+200C
  (U+200D/ZWJ PRESERVED for emoji sequences), BOM U+FEFF, LRM/RTL marks; NBSP variants U+00A0/U+202F→space;
  diacritics preserved; math symbols untouched; presentation ligatures `fi/fl`→`fi/fl` only
  (preserve `oe/ae`). Collapse 2+ spaces → 1 (preserve `\n`). `normalize(text, enabled)` gate.
- [ ] 6. `emoji.py` (R19/R20): post-marker extraction; `describe` (default) = `emoji` package demojize
  to `:name:` then space; `strip` = remove; `keep` = pass through. MUST NOT strip inside `<|...|>`
  (markers parsed first). ZWJ sequences preserved under `keep`.
- [ ] 7. `markers.py` (R2/R14/R16/R17/R18): single left-to-right scan, regex
  `<\|(\w+)(?::([^|]*))?\|>`. Actions: `voice`→set `voice_id`, `style`→set `style` (reset on `\n`),
  `lang`→set language + re-derive voice (keep prev + ERROR on unknown/unsupported),
  `pause:MS`→insert silence (default 250), `rescan`→split boundary, `set_emoji/...`, `expansion/...`,
  `normalizer/...`, `numbers/...`. Bare/unknown → literal text. MUST NOT raise on bad payload.
- [ ] 7b. `expand.py` (R10/R11/R12): FR = acronyms/abbreviations only
  (M.→Monsieur, Mme→Madame, M/Mme/Mlle/Dr/Pr/Me/URL/IRC/INRIA/etc.); elision reversion REMOVED.
  EN = full contractions + double (`gonna`/`wanna`/`gotta`) + informal (`'em`, `ma'am`) + `let's`.
  `numbers:spell` → log once per process "not yet implemented" (R22), no-op v1.
- [ ] 7c. `chunker.py` (R3): `chunk(text, mode='sentence'|'paragraph', max_words=200)`.
  `sentence`: split on sentence boundaries (`.!?` + space); `paragraph`: split on `\n\n` boundaries.
  Respect `\n\n` paragraph boundaries (never split mid-paragraph in `sentence` mode).
  Configurable `max_words` (default 200). Returns list of text chunks.
- [ ] 8. `pipeline.py` (R3/R4/R5/R6/R7/R8/R13): orchestrate normalize→emoji→markers→expand→chunk,
  splitting into `Run` segments; double-space padding before each audio run (G5); protected tokens
  (markers + control tags) never treated as text. Wire `chunker.py` into pipeline after expand.

## Dependencies
Depends on sub-foundation (`Run`, `VoicepackIndex`).

## Verification
- **`tests/test_normalizer.py`**:
  - `test_nfc`: `assert normalize('ca\u0301fe') == 'café'`
  - `test_html_unescape`: `assert normalize('&amp;') == '&'`
  - `test_zwj_preserved`: `assert '\u200d' in normalize('👨\u200d👩')`
  - `test_zwj_stripped`: `assert '\u200b' not in normalize('a\u200bb')`
  - `test_ligature`: `assert 'fi' in normalize('ﬁ')`
- **`tests/test_markers.py`**:
  - `test_voice_lang`: `runs = parse_markers('<|voice:alex|><|lang:fr|>hi'); assert runs[0].voice_id == 'alex'`
  - `test_lang_bad`: `runs = parse_markers('<|lang:zz|>hi'); assert runs[0].language == 'en'` (prev kept + ERROR)
  - `test_set_emoji`: `runs = parse_markers('<|set_emoji:strip|>hi'); assert runs[0].emoji_mode == 'strip'`
  - `test_malformed`: `runs = parse_markers('<|voice|>hi'); assert '<|voice|>' in runs[0].text` (literal)
- **`tests/test_expand.py`**:
  - `test_fr_acronym`: `assert expand('M.', 'fr') == 'Monsieur'`
  - `test_fr_elision_kept`: `assert expand("j'ai", 'fr') == "j'ai"` (unchanged)
  - `test_en_contraction`: `assert expand("don't", 'en') == "do not"`
  - `test_en_double`: `assert expand("gonna", 'en') == "going to"`
- **`tests/test_chunker.py`**:
  - `test_sentence_mode`: `chunks = chunker.chunk('A. B. C.', mode='sentence', max_words=1); assert len(chunks) == 3`
  - `test_paragraph_boundary`: `chunks = chunker.chunk('A.\n\nB.', mode='sentence', max_words=100); assert len(chunks) == 2`
  - `test_max_words`: `chunks = chunker.chunk('one two three four', mode='sentence', max_words=2); assert len(chunks) == 2`
- **`tests/test_pipeline.py`**:
  - `test_emoji_in_marker`: `runs = pipeline('text <|voice:😀|> more'); assert '😀' in runs[0].voice_id` (not stripped)
  - `test_double_space_pad`: `runs = pipeline('a b c'); assert runs[0].text.startswith('  ')` (double-space before run)

## Metis guardrails
- G1 marker scan single-pass `[^|]*`; never raise on bad marker.
- G3 ZWJ preserved; emoji post-marker.
- G4 FR acronyms-only (elision reversion removed — harmful, Metis-flagged).
- D11 missing voice resolved later in CLI, not here.
