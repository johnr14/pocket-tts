# sub-preprocessing — text preprocessing package

Context: The vendored `preprocessing/` package adapted from `danneauxs/Pocket-TTS-Spokenword`. Single source
of truth for marker/voice/lang/emoji/normalization/expansion/chunking. `build_runs()` (T10) is the public
interface consumed by BOTH the CLI (T11) and the pipecat service (T14).

Deliverables: `preprocessing/__init__.py`, `_types.py`, `normalizer.py`, `segmentation.py`, `chunker.py`,
`pause.py`, `expand.py`, `emoji.py`, `markers.py`, `pipeline.py`.

## Waves

### Wave 2 — preprocessing (deps foundation T1–T4; task order T5→T9 then T10; runtime pipeline is marker-aware per G12: markers→(normalize→emoji→expand per text segment)→pause→chunk)

### [x] T5 — `preprocessing/normalizer.py` [REQ:R1,R21] [GUARD:G3]
**Requirement (WHEN preprocessing input text, THE SYSTEM SHALL):** (a) `unicodedata.normalize("NFC", text)`;
(b) `html.unescape(text)`; (c) strip invisible control chars (U+0000–U+0008, U+000B, U+000C, U+000E–U+001F),
soft hyphen U+00AD, zero-width U+200B/U+200C (U+200D/ZWJ PRESERVED for emoji sequences), BOM U+FEFF,
LRM/RTL U+200E/U+200F/U+202A–U+202E, collapse 2+ spaces→1 (preserve `\n`); (d) map Unicode PUNCTUATION→ASCII
(smart quotes, en/em dashes, ellipsis, fractions, arrows, currency POSITIONAL `$5`⇒`5 dollars`/`5€`⇒`5 euros`,
guillemets `«»`⇒`"`); (e) map ONLY presentation ligatures `ﬁ`→`fi`, `ﬂ`→`fl` (linguistic `œ`/`æ` PRESERVED);
(f) NBSP variants U+00A0/U+202F/U+2009/U+2007/U+2060 → ASCII space; (g) NOT remap math/emoji (`×` stays `×`).
Diacritics PRESERVED (never ASCII-folded). Applied PER TEXT-SEGMENT after marker extraction, gated on
`normalize_on` state — skipped when `<|normalizer:off|>` is active (R21, G12).

**Acceptance criteria:**
- [a] `normalize("j'ai été cœur")` ⇒ `"j'ai été cœur"` (diacritics preserved)
- [b] `normalize("Bonjour\u202F!")` ⇒ `"Bonjour !"` (NBSP)
- [c] `normalize("&amp;&lt;")` ⇒ `"&<"` (html)
- [d] `normalize("3 × 4")` ⇒ `"3 × 4"` (math untouched)
- [e] `normalize("He said—really… ½ cup")` ⇒ `"He said-really... 1/2 cup"` with `\n` intact
- [f] `'\u200d' in normalize('👨\u200d👩')` ⇒ true (ZWJ preserved, G3)

**Verification:** `uv run pytest tests/test_preprocessing.py -v` — expect 6/6 pass.

**Must-NOT-Have:**
- MUST NOT ASCII-fold diacritics (é ≠ e)
- MUST NOT strip U+200D (ZWJ) — G3
- MUST NOT remap math symbols (× stays ×)

### [x] T6 — `preprocessing/emoji.py` [REQ:R20] [GUARD:G3]
**Requirement (WHEN processing emoji, THE SYSTEM SHALL):** apply the mode (strip/describe/keep) to the TEXT of
audio runs ONLY (never inside `<|...|>` marker payloads); `strip` removes emoji; `describe` replaces each with a
spoken name via the `emoji` package (graceful no-op + WARN once if absent, G13); `keep` leaves them. Mode is STATEFUL
(persists until next `<|set_emoji|>` or `\n`). Exotic tokens (URLs/@mentions/#hashtags/CJK) passed through + logged.

**Acceptance criteria:**
- [a] `apply_emoji("hi 😊", "strip")` ⇒ `"hi "`
- [b] `apply_emoji("hi 😊", "describe")` ⇒ `"hi <spoken name>"` from the `emoji` package's canonical name
  (e.g. `smiling_face_with_smiling_eyes`); graceful no-op (leave glyph) if `emoji` absent
- [c] emoji inside `<|voice:😀|>` is untouched (marker preserved) — G3

**Verification:** `uv run pytest tests/test_preprocessing.py -v` — expect 3/3 pass.

**Must-NOT-Have:**
- MUST NOT strip emoji inside `<|...|>` payloads (G3)
- MUST NOT crash if the `emoji` package is absent

### [x] T7 — `preprocessing/markers.py` [REQ:R5,R6,R7,R8,R14,R18,R19,R20,R21,R22] [GUARD:G1,G2,G6]
**Requirement (WHEN scanning markers, THE SYSTEM SHALL):** single left-to-right pass with payload regex `[^|]*`;
track `active_language`, `current_voice_id`, `active_state`, `emoji_mode`, `expand_on`, `normalize_on`,
`numbers_spell`. Resolutions: `<|voice:NAME|>` → (a) index `VOICES_ROOT/<NAME>/speaker_<LANG>.wav` under
`model_cache.get(L)`; (b) predefined HF/path/`hf://` → `get_state_for_audio_prompt(NAME)`; (c) else BUILT-IN via
`init_states(model.flow_lm, batch_size=1, sequence_length=1)` + ERROR (D11). `<|style:NAME|>` →
`vid/<NAME>_<LANG>.wav` → fallback `vid/speaker_<LANG>.wav` → built-in + ERROR. `<|lang:CODE|>` → re-derive
current voice under the new language (R18); reset style. `<|rescan|>` → `voicepack_index.reload()`. Control
tags `<|set_emoji:MODE|>`, `<|expansion:on|off|>`, `<|normalizer:on|off|>`, `<|numbers:spell|off|>`. `\n` → style
reverts to base, voice persists (D5). LRU voice-state cache (owned by this resolver) keyed
`(language, profile_path)` with maxsize ≥16 (R8); on FIRST load of a local `.wav`/`.mp3` voice, EXPORT a
`.safetensors` sidecar next to the source (same stem+lang, never cross-language); subsequent loads READ the
sidecar. Bare/empty
marker or unknown tag → literal text + WARN once (G13); all loads try/except → built-in + ERROR, never raise.

**Acceptance criteria:**
- [a] `<|voice:alba|>` with local `voices/alba/speaker_en.wav` resolves; unknown id → built-in + ERROR, no crash
- [b] `<|voice:alba|><|style:whisper|>` with `whisper_fr.wav` loads it; missing style → `speaker_fr.wav`; missing both → built-in
- [c] `"<|voice:alba|> hi\n<|style:whisper|> bye"` ⇒ hi=alba base, bye=alba/whisper; `"\nmore"` ⇒ alba base (R7/D5)
- [d] `<|lang:fr|>` with no `<|voice|>` re-derives state under FR model (never EN state) (R18)
- [e] `<|lang:zz|>` ⇒ previous language + ERROR, no crash (R14)
- [f] sidecar `speaker_fr.safetensors` written next to `speaker_fr.wav`; EN load of same voice does NOT reuse the FR sidecar (R8)
- [g] `<|voice:<|set_emoji:strip|>|>` treated literally, never nests (G1)
- [h] `<|lang:fr|>` when FR model load raises `ModelLoadError` ⇒ keep EN + ERROR, no crash (G11/G13)

**Verification:** `uv run pytest tests/test_voice_style.py -v` — expect 8/8 pass.

**Must-NOT-Have:**
- MUST NOT call `get_state_for_audio_prompt(None)` for built-in fallback (G6) — use `init_states(...)`
- MUST NOT nest a marker inside another's payload (G1)
- MUST NOT use a state from one language's model with another (R18)

### [x] T8 — `preprocessing/expand.py` [REQ:R11] [GUARD:G4]
**Requirement (WHEN expanding, THE SYSTEM SHALL):** per-language `CONTRACTIONS[lang]`/`ACRONYMS[lang]`. EN full
contractions incl. double (`couldn't've`) + informal (`gonna/wanna/gotta/'em/ma'am`). FR acronyms/abbreviations
ONLY (`M.`→`Monsieur`, `Mme`→`Madame`, `Dr`→`Docteur`, `etc.`→`et cetera`, `av.`→`avenue`); elision reversion
(`j'ai`→`je ai`, `l'homme`→`le homme`) REMOVED. IT/PT acronym hook; DE/ES fused forms out-of-scope. Gated by
`--expand-contractions` OR `<|expansion:on|>`; `<|expansion:off|>` overrides the flag; active language only; default OFF.

**Acceptance criteria:**
- [a] EN + flag ⇒ `don't`→`do not`; `couldn't've`→`could not have`
- [b] FR + flag ⇒ `M.`→`Monsieur`; NO `j'ai`→`je ai` (G4)
- [c] `<|expansion:off|>` after flag ⇒ no expansion
- [d] DE + flag (no map) ⇒ unchanged

**Verification:** `uv run pytest tests/test_preprocessing.py -v` — expect 4/4 pass.

**Must-NOT-Have:**
- MUST NOT expand French elisions (`j'ai`, `l'homme`) — G4/D13
- MUST NOT apply a language's map to another language's text

### [x] T9 — `preprocessing/segmentation.py` + `preprocessing/chunker.py` [REQ:R2,R3]
**Requirement (WHEN splitting, THE SYSTEM SHALL):** (R2) split on `[.!?]+` keeping the delimiter; protect all
`<|...|>` tokens + decimal numbers; NOT split after known abbreviations (baseline set from the reference `generate_stream.py` `_ABBREVIATIONS`:
Dr, Mr, Mrs, Ms, Sr, Jr, St, vs, etc, Prof, M, Mme, Mlle, av, n°, vol, p, pp, fig, ex, cf; extendable); append
orphaned closing
quotes to the preceding sentence. (R3) support `sentence`/`paragraph` modes with configurable `max_words`
(default paragraph, ≈60); never split across a paragraph boundary (`\n\n`).

**Acceptance criteria:**
- [a] `"Mr. Smith went home. He said \"hi\"."` ⇒ 2 sentences; `"3.14 blah."` unsplit at decimal; closing quote attached
- [b] `"para one\n\npara two"` never merges paragraphs; a long paragraph splits at a sentence boundary
- [c] `max_words=60` default honored

**Verification:** `uv run pytest tests/test_preprocessing.py -v` — expect 3/3 pass.

**Must-NOT-Have:**
- MUST NOT split inside any `<|...|>` token
- MUST NOT split across `\n\n` (paragraph boundary)

### [x] T10 — `preprocessing/pause.py` + `pipeline.py` + `__init__.py` (`build_runs`) [REQ:R4,R2,R3] [GUARD:G5]
**Requirement (WHEN building runs, THE SYSTEM SHALL):** `build_runs(text, default_voice, default_style, default_language,
voices_dir, expand_contractions, model_cache, voicepack_index, emoji_mode="describe", normalize_on=True,
numbers_spell=False) -> list[Run]`; parse `<|pause|>`/`<|pause:MS|>`
into pause runs (default 250 ms; non-numeric MS → 250 + WARN, negative → 0 — G10); orchestrate
markers→(per segment: normalize→emoji→expand)→pause→chunk (marker-aware, G12); `default_style` sets the initial
style (resets on first `\n`, D5); filter empty/whitespace-only runs AFTER emoji strip (G9 — emoji-only + `strip` →
empty must be filtered, never ValueError); double-space pad every
audio run (G5); produce ordered `Run` objects (`Run(kind, language, state, voice_id, style, text, ms)`).
`_types.py` holds preprocessing-local types ONLY; `Run` is imported from `pocket_tts_stream.state` (T4, single
source of truth).

**Acceptance criteria:**
- [a] `<|pause:500|>` ⇒ 500 ms pause run; `<|pause|>` ⇒ 250 ms
- [b] mixed `<|lang|>/<|voice|>/<|style|>/<|rescan|>` sample yields correct ordered runs
- [c] each audio run's text is wrapped in double spaces (G5)

**Verification:** `uv run pytest tests/test_preprocessing.py -v` — expect 3/3 pass; integration test on mixed sample.

**Must-NOT-Have:**
- MUST NOT double-space pause runs
- MUST NOT pre-split runs at `\n` (only style state reverts at `\n`; R3's paragraph rule is exercised here)

## Dependencies
Depends on sub-foundation (T1–T4) for `Run`, `ModelCache`, `VoicePackIndex`. T10 depends on T5–T9.
