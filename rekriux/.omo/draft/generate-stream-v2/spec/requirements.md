# Requirements — `generate-stream-v2`

All requirements are EARS-form: `WHEN [condition] THE SYSTEM SHALL [behavior]`.
Acceptance criteria state how each is verified.

## Functional

**R1 — Unicode normalization (universal).** WHEN preprocessing input text, THE SYSTEM SHALL: (a)
`unicodedata.normalize("NFC", text)`; (b) `html.unescape(text)`; (c) strip invisible control chars
(U+0000–U+0008, U+000B, U+000C, U+000E–U+001F), soft hyphen U+00AD, zero-width U+200B–U+200D (U+200D/ZWJ PRESERVED for emoji sequences), BOM U+FEFF, LRM/RTL marks U+200E/U+200F/U+202A–U+202E, and
collapse 2+ spaces → 1 (preserve `\n`); (d) map Unicode PUNCTUATION→ASCII: smart quotes, en/em dashes,
ellipsis, fractions, arrows, currency POSITIONAL (`$5`⇒`5 dollars`, `5€`⇒`5 euros`), guillemets `«»`⇒`"`
(not `<<`/`>>`); (e) map ONLY presentation ligatures `ﬁ`→`fi`, `ﬂ`→`fl`; linguistic ligatures `œ`/`æ` SHALL be
PRESERVED; (f) normalize NBSP variants U+00A0/U+202F/U+2009/U+2007/U+2060 → ASCII space (FR typography);
(g) NOT remap math/emoji symbols (`×` stays `×`). Diacritic letters (é è ê à ù ç œ æ …) SHALL be PRESERVED
(never ASCII-folded). Applies to ALL languages.
- AC (diacritics): `normalize("j'ai été cœur")` ⇒ `"j'ai été cœur"`.
- AC (nbsp): `normalize("Bonjour\u202F!")` ⇒ `"Bonjour !"`.
- AC (html): `normalize("&amp;&lt;")` ⇒ `"&<"`.
- AC (math): `normalize("3 × 4")` ⇒ `"3 × 4"`.
- AC (orig): `normalize("He said—really… ½ cup")` ⇒ `"He said-really... 1/2 cup"` with `\n` intact.

**R2 — Sentence segmentation.** WHEN splitting sentences, THE SYSTEM SHALL split on `[.!?]+` keeping
the delimiter, protect `<|pause|>`/`<|voice|>`/`<|style|>`/`<|lang|>`/`<|rescan|>`/`<|set_emoji|>`/
`<|expansion|>`/`<|normalizer|>`/`<|numbers|>` tokens and decimal numbers (i.e. never split inside any `<|...|>`
token), NOT split after known abbreviations (extended set), and append orphaned closing quotes to the
preceding sentence.
- AC: `"Mr. Smith went home. He said \"hi\"."` ⇒ 2 sentences; `"3.14 blah."` not split at decimal;
  `"He said \"hi\"."` closing quote attached. (Unit test.)

**R3 — Chunking.** WHEN chunking, THE SYSTEM SHALL support `sentence`/`paragraph` modes with configurable
`max_words`, NOT split across a paragraph boundary (`\n\n`). Default paragraph, `max_words`≈60. (The
pocket-tts model further splits internally; the outer chunker exists for paragraph/marker integrity.)
- AC: paragraphs separated by `\n\n` never merged; long paragraph split at sentence boundaries. (Unit.)

**R4 — Pause tokens.** WHEN text contains `<|pause|>`/`<|pause:MS|>`, THE SYSTEM SHALL insert `MS` ms
silence (default 250).
- AC: `<|pause:500|>` ⇒ 500 ms; `<|pause|>` ⇒ 250 ms. (Unit.)

**R5 — Voice marker (language-bound, voicepack-aware).** WHEN text contains `<|voice:NAME|>`, THE
SYSTEM SHALL resolve the active interlocutor as follows (in order): (a) if `NAME` is a known voicepack
id in the `VoicePackIndex` for the ACTIVE language → `VOICES_ROOT/<NAME>/speaker_<LANG>.wav`; (b) else if
`NAME` is a predefined HF voice name or a path/`hf://` URL → pass through to
  `get_state_for_audio_prompt(NAME)`; (c) else → use the BUILT-IN voice (no cloning) for the active language
   by constructing an UNCONDITIONED state via `init_states(model.flow_lm, batch_size=1, sequence_length=1)`
   (imported from `pocket_tts.modules.stateful_module`); log an ERROR, and continue. THE SYSTEM SHALL NOT raise on a missing or
  unloadable voice/audio file (D11). The resolved state is bound to `(active_language, resolved_profile)`.
- AC: `<|voice:alba|>` with a local `voices/alba/speaker_en.wav` loads it; a bare unknown id logs an error and
  falls back to the built-in (no-clone) voice without crashing. (Mocked + index fixture.)

**R6 — Style marker (language-bound, voicepack-aware).** WHEN text contains `<|style:NAME|>`, THE
SYSTEM SHALL resolve `<VOICES_ROOT>/<current_voice_id>/<NAME>_<LANG>.wav` under the active language's
model. If that file is unavailable, THE SYSTEM SHALL fall back to `<VOICES_ROOT>/<current_voice_id>/
speaker_<LANG>.wav` (base of current voice); if that is also unavailable, to the BUILT-IN (no-clone) voice for
the active language by constructing an unconditioned `init_states(model.flow_lm, batch_size=1,
sequence_length=1)` state (no audio prompt; model's base voice). THE SYSTEM SHALL log an ERROR and not crash on
a missing style/audio file (D11).
- AC: `<|voice:alba|><|style:whisper|>` with `voices/alba/whisper_fr.wav` loads it; missing style ⇒
  `speaker_fr.wav`; missing both ⇒ built-in (no-clone) voice + error log. (Mocked + index fixture.)

**R7 — Persistence / reset (D5 CONFIRMED).** WHEN a `<|style|>` is active and a newline `\n` is
encountered, THE SYSTEM SHALL revert to the current voice's base (`speaker_<LANG>.wav`) state. WHEN a
`<|voice|>` marker is encountered, THE SYSTEM SHALL make that voice persist until the next `<|voice|>`
marker and reset style to none. Newline does NOT reset voice.
- AC: `"<|voice:alba|> hi\n<|style:whisper|> bye"` ⇒ hi=alba base, bye=alba/whisper; `"\nmore"` ⇒ alba base.

**R8 — Caching (language-aware, per-language sidecar).** WHEN a local profile file is loaded, THE SYSTEM
SHALL cache its voice state in an LRU (maxsize ≥ 16) keyed by `(language, profile_path)`; for `.wav`/
`.mp3` sources SHALL export a `.safetensors` sidecar NEXT TO THE SOURCE WITH THE SAME STEM+lang
(`speaker_fr.wav` → `speaker_fr.safetensors`), so the sidecar is per-language and never shared across
languages. Predefined/path/URL voices use the in-memory LRU only (no on-disk sidecar).
- AC: re-loading `speaker_fr.wav` uses the sidecar; an EN load of the same voicepack does NOT reuse an
  FR sidecar. (Mocked + filesystem check.)

**R9 — Streaming generation (language-aware).** WHEN generating, for each run THE SYSTEM SHALL call
  `model_cache.get(run.language).generate_audio_stream(state, fragment, copy_state=True)` and write the 1-D
float32 `[-1,1]` chunks incrementally to the sink (WAV or raw PCM int16 stdout). `copy_state=True`
preserves cached states; each run is generated independently from its pristine voice state.
- AC: valid WAV; `--pcm-out` writes int16 PCM to stdout. (Mocked; HF test skipped.)

**R10 — Pipecat service.** THE pipecat service SHALL subclass `TTSService`, implement `run_tts` yielding
frames via the same streaming pattern, SHALL parse the same `<|voice|>`/`<|style|>`/`<|lang|>`/
`<|rescan|>` markers with identical rules (R5–R8, R17, R19), and SHALL use the shared `ModelCache` +
voice-state cache + `VoicePackIndex` without reloading weights per run. Unlike the reference,
`language`/`model` switch per run via `ModelCache`. `voice` runtime-updatable.
- AC: `run_tts("<|lang:fr|><|voice:alba|> hi")` uses the FR model + `voices/alba/speaker_fr.wav`; mocked.

**R11 — Localized expansion (contractions + acronyms).** THE SYSTEM SHALL provide a per-language
registry (`CONTRACTIONS[lang]` / `ACRONYMS[lang]` dicts) of SAFE spoken expansions only. EN SHALL expand
contractions (full: incl. double `couldn't've` + informal `gonna/wanna/gotta/'em/ma'am`). FR SHALL expand
acronyms/abbreviations ONLY (e.g. `M.`→`Monsieur`, `Mme`→`Madame`, `Dr`→`Docteur`, `etc.`→`et cetera`,
`av.`→`avenue`); the linguistically HARMFUL French elision reversion (`j'ai`→`je ai`, `l'homme`→`le homme`)
is REMOVED (SentencePiece handles elisions natively; reversion is ungrammatical and degrades output). IT/PT
hook (acronyms); DE/ES fused forms out-of-scope (separate matcher, not shipped). WHEN `--expand-contractions`
is set OR `<|expansion:on|>` is active for the run's language, THE SYSTEM SHALL apply that language's safe map;
`<|expansion:off|>` disables for the rest of text (overrides the flag). Active language only. Default OFF.
- AC: EN+flag ⇒ `don't`→`do not`; FR+flag ⇒ `M.`→`Monsieur` (NO elision reversion); `<|expansion:off|>` after
  flag ⇒ no expansion; DE+flag (no map) ⇒ unchanged. (Unit.)

**R12 — Repo.** THE new code SHALL reside in a standalone git repo at `rekriux/` with a `.gitignore`
excluding venv, `__pycache__`, `*.wav`/`*.safetensors` artifacts (unless added), `output.*`, and `.omo/`.
- AC: `git -C rekriux status` shows tracked source; ignored patterns match (`git check-ignore` passes).

**R20 — Emoji / symbol handling (after marker extraction).** THE SYSTEM SHALL process emojis only on
the TEXT of audio runs (never inside `<|...|>` marker payloads) via `<|set_emoji:MODE|>` (MODE ∈
{strip, describe, keep}) or `--emoji-mode` (default **describe**). `strip` removes emoji; `describe` replaces
each emoji with a spoken name (e.g. 😊 → `smiley face`) using the `emoji` package (graceful fallback if the
package is absent); `keep` leaves them. The mode is STATEFUL like style: it persists from the marker until the
next `<|set_emoji|>` or a newline `\n`. Exotic tokens (URLs, `@mentions`, `#hashtags`, CJK) are OUT OF SCOPE:
passed through + logged, never crash.
- AC: `<|set_emoji:strip|>` removes 😊; `<|set_emoji:describe|>` → `smiley face`; emoji inside `<|voice:😀|>`
  is untouched (marker preserved). (Unit; emoji lib present/absent.)

**R21 — Normalizer toggle.** THE SYSTEM SHALL honor `<|normalizer:on|off|>` (default on; also `--no-normalize`
flag) to toggle R1 normalization for the rest of the text. Useful for already-normalized input.
- AC: `<|normalizer:off|>` leaves smart quotes intact. (Unit.)

**R22 — Number-to-words toggle (wired, out-of-scope v1).** THE SYSTEM SHALL recognize `<|numbers:spell|off|>`
(default off). In v1 it is WIRED (parsed + stored as a preprocessing setting) but a NO-OP: digits/punctuation
are passed to the pocket-tts model (trained on digit text). THE SYSTEM SHALL log once that `spell` is not yet
implemented. (Future: num2words integration — ROADMAP.)
- AC: `<|numbers:spell|>` parses without error and logs 'not implemented'; text passed through. (Unit.)

## Non-functional
**R13 — Compatibility (intentional changes documented).** THE SYSTEM SHALL keep the existing
`generate_stream.py` flags `-v`, `-l`, `--lsd-decode-steps`, `--temperature`, `--noise-clamp`,
`--eos-threshold`, `--frames-after-eos`, `--max-tokens`, `--quantize`, `--seed`, `--quiet`,
`--print-chunks`, `--dry`. THE SYSTEM SHALL treat the following legacy flags as REMOVED (replaced):
`-c/--chunk-size` (replaced by `--max-words`/`--mode`), `--no-copy-state` and `--reset-every`
(replaced by per-run independent generation + `ModelCache`). Rationale documented in README.
- AC: v2 help shows the new flag set; removed flags print a clear deprecation note or are absent.

**R14 — Failure safety (D7/D11).** WHEN a `<|voice:X|>` is unresolvable or its audio file is
missing/unloadable, THE SYSTEM SHALL log an ERROR and fall back to the BUILT-IN voice (no cloning) for the
active language by constructing an unconditioned `init_states(model.flow_lm, batch_size=1, sequence_length=1)`
state; it SHALL NOT raise. WHEN a `<|style:X|>` is unavailable,
THE SYSTEM SHALL log an ERROR and fall back to `speaker_<LANG>.wav` (base of current voice), then the BUILT-IN
voice. WHEN a marker is malformed (empty name) or an unknown tag, THE SYSTEM SHALL treat it as literal text.
  WHEN `<|lang:X|>` is an unknown/invalid code, THE SYSTEM SHALL keep the previous active language + ERROR log
  (never raise) (R17).
All voice/style/profile loads SHALL be wrapped so a missing audio file NEVER crashes the run (CLI continues;
pipecat yields `ErrorFrame` only if NO state is available). ANY input (empty string, only markers, only emoji,
only whitespace) SHALL yield silence or a clear error, never an exception.
- AC: missing voice file ⇒ built-in voice + error log, no crash; missing style ⇒ base/then built-in + error
  log; unknown tag ⇒ literal; empty/only-marker input ⇒ no exception. (Mocked.)

**R15 — Out-of-scope exclusion.** THE SYSTEM SHALL NOT implement emotion analysis, GUI, m4b, or ASR.

**R16 — Startup validation (D8).** WHEN the program starts, THE SYSTEM SHALL (1) build the
`VoicePackIndex` from `VOICES_ROOT`, (2) load the default language model, and (3) validate the default
voice by deriving its state; if any fails (unknown language/model or unloadable default voice), THE
SYSTEM SHALL fail fast with a clear error BEFORE any output. `--dry` SHALL skip model loading/validation
intentionally.
- AC: `--voice` pointing at a missing file ⇒ immediate clear error, no WAV created (subprocess test:
  non-zero exit, stderr message, no output file).

**R17 — Multilingual model cache (D6).** WHEN text contains `<|lang:CODE|>`, THE SYSTEM SHALL select the
pocket-tts model for that language (short-code→model map aligned with pipecat's `LANGUAGE_MAP`;
full model names pass through; default = `--language`). Models SHALL be held in a `ModelCache` with LRU
cap (`--max-models`, default 4) + idle-time eviction (`--model-idle-time`, default 300 s); on eviction
the model is released. Eviction is lazy on access (no background thread — pocket-tts is not thread-safe;
  generation is single-threaded; pipecat serializes per model via a lock). WHEN `<|lang:CODE|>` is an
  unknown/invalid code, THE SYSTEM SHALL keep the PREVIOUS active language, log an ERROR, and continue
  (never raise) (R14).
- AC: en→fr→en reuses cached FR model (load once); idle eviction reloads on next use; >`--max-models`
  evicts LRU; concurrent pipecat calls serialize; `<|lang:zz|>` ⇒ previous language + error, no crash. (Fake-model
  factory + lock test.)

**R18 — State-language binding (D6).** THE SYSTEM SHALL NOT use a voice/style state produced by one
language's model with a different language's model; state caches are keyed by `(language, profile_path)`,
and `<|lang:CODE|>` SHALL re-derive the current voice under the new language before any generation. For a
  predefined HF voice name or path/URL (not in the index), `<|lang:CODE|>` SHALL re-run `get_state_for_audio_prompt(name)`
  under the new model, wrapped in try/except → built-in fallback on failure (R14, D11).
- AC: after `<|lang:fr|>` with no `<|voice|>`, the active state is re-derived under the FR model (never an
  EN state used with FR). (Mocked.)

**R19 — VoicePackIndex.** THE SYSTEM SHALL maintain a `VoicePackIndex` that scans `VOICES_ROOT` at launch
and indexes, per `voice_id`, the files `speaker_<LANG>.wav`(`.safetensors`) and
`{style}_{LANG}.wav`(`.safetensors`) for every discovered language. THE SYSTEM SHALL re-scan when a
requested `voice_id`/`style` is not found in the index (cache-miss) and when a `<|rescan|>` marker is
encountered.
- AC: adding `voices/bob/speaker_en.wav` then using `<|voice:bob|>` works without restart; `<|rescan|>`
  refreshes the index. (Fixture + test.)
