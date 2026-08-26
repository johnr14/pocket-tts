# Design — `generate-stream-v2`

> Decision-complete design implementing R1–R19. Cites research artifacts.

## 1. Module layout (rekriux/ standalone repo)
```
rekriux/
  .git/ .gitignore README.md requirements.txt pyproject.toml
  preprocessing/
    __init__.py            # exposes build_runs() — SINGLE source of marker/voice/lang truth
    _types.py              # Run(kind, language, state, text, ms)
    normalizer.py           # NFC, html.unescape, control/zero-width strip (ZWJ preserved), NBSP, ligatures (R1)
    emoji.py                # emoji/symbol handling per <|set_emoji:MODE|> / --emoji-mode (R20)
    markers.py              # marker parse + resolution + LRU voice-state cache + control tags (R2,R5–R8,R14,R16–R22)
    expand.py               # per-language: en (contractions full), fr (acronyms/abbreviations only) (R11)
    chunker.py              # SmartChunker (sentence/paragraph, word-count) (R3)
    pipeline.py             # orchestrate normalize→emoji→markers→expand→chunk; double-space pad (G5)
  pocket_tts_stream/
    __init__.py             # package init
    paths.py                # VOICES_ROOT, MODELS_DIR, DEFAULT_SINK_RATE
    model_cache.py          # ModelCache (LRU + idle eviction) + language→model map (R17)
    state.py                # Run dataclass + VoicepackIndex (R19)
    cli.py                  # generate_stream_v2 CLI (R9,R12,R13,R16)
    tts_run.py              # per-run runner (voice resolution, init_states fallback, R14)
    server.py               # pipecat PocketTTSProcessor + FastAPI app (R10)
  voices/                   # voicepack collection (speaker_<LANG>.wav, <style>_<LANG>.wav)
  examples/pipecat_pipeline.py
  tests/ ...
```

## 2. Voicepack convention (user-specified, R5–R6, R19)
Under `VOICES_ROOT` (`--voices-dir` / env `POCKET_TTS_VOICES_DIR`):
```
<voice_id>/
  speaker_<LANG>.wav        # default voice for LANG (e.g. speaker_en.wav, speaker_fr.wav)
  <style>_<LANG>.wav        # style variant (e.g. whisper_fr.wav, angry_en.wav)
```
`LANG` = short code (`en`, `fr`, `de`, `es`, `it`, `pt`). Predefined HF voices (`alba`, …) and
explicit paths/`hf://` URLs work without a local dir (pass-through); their styles are a no-op (warn).

## 3. VoicePackIndex (R19)
- `VoicePackIndex(root)`: `scan()` walks `root`; for each subdir `vid/`, globs `*.wav`/`*.safetensors`;
  matches `speaker_(?P<lang>\w+)` → `index[vid][lang].speaker`; `(?P<style>\w+)_(?P<lang>\w+)` →
  `index[vid][lang].styles[style]`. Stores mtime.
- `get(vid, lang, style=None)` → path or None.
- `reload()` re-scans. Called at launch, on cache-miss in resolution, and on `<|rescan|>`.

## 4. Preprocessing pipeline (single source of truth)
`build_runs(text, default_voice, default_language, voices_dir, expand_contractions, model_cache,
voicepack_index) -> list[Run]` where `Run(kind, language, state, voice_id, style, text)` /
  `Run(kind="pause", ms)`; `voice_id`/`style` are the resolved ids (None for built-in/no-style).
Steps:
0. `text = unicodedata.normalize("NFC", text)`; `text = html.unescape(text)` (R1).
1. `text = normalize_unicode_punctuation_preserve_newlines(text)` (R1, universal): strip invisible
   control/zero-width/BOM/soft-hyphen + LRM/RTL marks; collapse 2+ spaces→1 (keep `\n`); map Unicode
   punctuation→ASCII (smart quotes, dashes, ellipsis, fractions, arrows, currency positional, `«»`→`"`);
   presentation ligatures `ﬁ/ﬂ`→`fi/fl` only (preserve linguistic `œ/æ`); NBSP variants
   (U+00A0/U+202F/U+2009/U+2007/U+2060)→space; math/emoji symbols untouched. Diacritics PRESERVED.
   Skipped when `<|normalizer:off|>` is active (R21).
2. **Marker/voice/lang resolution** (`voice_style.resolve`, R5–R8, R11, R14, R18, R19, R20–R22): scan for
   `<|voice:NAME|>`, `<|style:NAME|>`, `<|lang:CODE|>`, `<|rescan|>`, `<|set_emoji:MODE|>`,
   `<|expansion:on|off|>`, `<|normalizer:on|off|>`, `<|numbers:spell|off|>`, `\n`. Track `active_language`
   (from `<|lang|>` or default), `current_voice_id`, `active_state`, `emoji_mode`, `expand_on`, `normalize_on`,
   `numbers_spell`. Markers are parsed by a SINGLE LEFT-TO-RIGHT scan with payload `[^|]*` (a marker cannot nest
   inside another's payload; `<|voice:<|set_emoji:strip|>|>` → literal `<|voice:<` + emoji toggle + literal `|>`);
   a bare `<|voice|>`/`<|style|>` (no `:name`), empty name, or unknown tag → literal text (R14).
   - `<|voice:NAME|>`: resolve (a) index→`vid/speaker_<LANG>.wav` under `model_cache.get(L)`; (b)
     else pass-through `get_state_for_audio_prompt(NAME)`; (c) else **built-in voice (no clone)**
     an unconditioned `init_states(model.flow_lm, batch_size=1, sequence_length=1)` state (no audio prompt;
     model's base voice) + ERROR log (D11). Set `current_voice_id`, reset style. Cache key
     `(L, resolved_path)`.
   - `<|style:NAME|>`: if `current_voice_id` in index and `vid/<NAME>_<LANG>.wav` exists → load under
     `model_cache.get(L)`; else fallback to `vid/speaker_<LANG>.wav`; else built-in voice (no clone) + ERROR
     log (D11). Warn on fallback.
   - `<|lang:CODE|>`: `L' = language_to_model(CODE)`; **re-derive `current_voice_id` under `L'`**
     (index `vid/speaker_<L'>.wav` under `model_cache.get(L')`, or built-in if unavailable); reset style (R18).
   - `<|set_emoji:MODE|>`: set `emoji_mode` (persists until next `<|set_emoji|>` or `\n`).
   - `<|expansion:on|off|>`: set `expand_on` for the active language; `off` overrides `--expand-contractions`.
   - `<|normalizer:on|off|>`: set `normalize_on` (R21).
   - `<|numbers:spell|off|>`: set `numbers_spell` (wired, no-op v1; log once) (R22).
   - `<|rescan|>`: `voicepack_index.reload()`; no audio emitted.
   - `\n`: if style active → revert `active_state` to `vid/speaker_<LANG>.wav` (base of current voice, or
     built-in); reset `emoji_mode` to default (like style). Voice persists (R7, R20).
   Produces ordered `(language, state, substring)` runs. Voice-state LRU keyed `(language, profile_path)`
   (R8); for local `.wav`/`.mp3`, export `<stem>_<LANG>.safetensors` sidecar next to source (per-language,
   no cross-lang reuse). Every `get_state_for_audio_prompt`/file load wrapped in try/except → built-in
   fallback + ERROR log, never raises (R14, D11).
3. **Emoji handling (post-marker, per audio run)** (R20): apply `emoji_mode` to each audio run's text ONLY
   (marker payloads already extracted in step 2, so `<|voice:😀|>` is never stripped). Uses `emoji` package.
4. Per audio run, contraction-expand using that run's language map if `expand_on` or `--expand-contractions`
   (active language only; FR = acronyms/abbreviations, elisions removed) (R11).
5. Parse `<|pause|>` → audio/pause Runs (`language=None` for pauses).
6. (Optional) split long audio-run text by `max_words` via `chunker` (R3); sub-pieces keep
   `(language, state)`. The chunker receives each run's FULL text (which may contain `\n\n`); sentence/paragraph
   modes respect paragraph boundaries (R3). Runs are NOT pre-split at newlines in step 2 (only the style state
   reverts at `\n`), so R3's paragraph rule is exercised here, not vacuously.

## 5. `preprocessing/models.py` — `ModelCache` (R17)
- `language_to_model(code)`: short→full aligned with pocket-tts `LANGUAGE_MAP` (`en`→`english`,
  `fr`→`french_24l`, `de`→`german_24l`, `es`→`spanish_24l`, `it`→`italian`, `pt`→`portuguese`);
  full names pass through. **Verified against pocket-tts `tts_model.py:252`**: supported values are
  `english` (=`english_2026-04`), `english_2026-01`, `french_24l`, `german_24l`, `portuguese`,
  `italian`, `spanish_24l`. The map is the single source for short codes and MUST be re-checked if
  pocket-tts adds languages.
- `ModelCache(max_models=4, idle_time=300, lock=None)`: `get(code)` → cached `TTSModel` or loads via
  `TTSModel.load_model(language=...)` (in `asyncio.to_thread` for pipecat); LRU + idle eviction on
  access; `del` to free. For pipecat, a per-call `asyncio.Lock` serializes overlapping `run_tts` on the
  same model (pocket-tts not thread-safe).

## 6. `generate_stream_v2.py` (R9, R12, R13, R16)
- Flags: keep `-v -l --lsd-decode-steps --temperature --noise-clamp --eos-threshold --frames-after-eos
  --max-tokens --quantize --seed --quiet --print-chunks --dry`; ADD `--mode`, `--max-words`,
  `--expand-contractions`, `--emoji-mode {strip,describe,keep}` (default describe), `--no-normalize`,
  `--voices-dir` (env `POCKET_TTS_VOICES_DIR`),
  `--pcm-out`, `--model-idle-time` (300), `--max-models` (4). REMOVED `-c/--chunk-size`,
  `--no-copy-state`, `--reset-every` (documented in README; R13).
- **Startup (R16):** `index = VoicePackIndex(voices_dir); index.scan()`; `model_cache =
  ModelCache(...)`; `default_model = model_cache.get(default_language)`;
  `voice_style.resolve_default(default_voice, default_language, model_cache, voicepack_index)` — using the
  SAME resolver as runtime markers (R5 a→b→c); `default_voice=None` ⇒ built-in (unconditioned `init_states`). On
  failure (unknown voicepack/predefined/path or unloadable file) raise clear error BEFORE any sink. `--dry` skips
  this (R16).
- Generation: `runs = build_runs(...)`. Sink sample rate = `default_model.sample_rate` (all pocket-tts
  models 24 kHz). For each run: audio → `model = model_cache.get(run.language)`;
  `generate_audio_stream(run.state, "  " + run.text + "  ", copy_state=True)` → write; pause →
  `_make_silence(sink_sample_rate, ms)`. `--pcm-out` → int16 PCM to stdout. **Padding:** each audio run's
  text is wrapped in double spaces (matches the official `generate_stream.py` prosody convention).
  **Merge:** consecutive runs are concatenated (no crossfade), as both reference implementations do; pauses
  are silence tensors between runs.

## 7. `pipecat_pocket_tts.py` (R10)
- Subclass `TTSService` (verified + context7). Holds `ModelCache`, voice-state cache, `VoicePackIndex`.
  `run_tts(text, context_id)`: `runs = build_runs(text, self._settings.voice, lang, self._voices_dir,
  expand_contractions, self._model_cache, self._voicepack_index)`; per run `model =
  self._model_cache.get(run.language)` (serialized by lock); `audio_iterator` over
  `generate_audio_stream(run.state, "  " + run.text + "  ", copy_state=True)` in `asyncio.to_thread` (double-space
  padding for prosody, per reference convention); convert float32
  `[-1,1]`→int16 PCM; yield via `_stream_audio_frames_from_iterator`/`TTSAudioRawFrame`; `stop_ttfb_metrics`
  once after first frame. Pause runs → silence frames. `try/except`→`ErrorFrame`. `language`/`model`
  switch per run via `ModelCache` (NOT fixed at load, unlike reference).

## 8. Error handling (R14, D7, D11)
- Invalid/missing `<|voice|>` → ERROR log + BUILT-IN voice (no clone) for active language
  via an unconditioned `init_states(model.flow_lm, batch_size=1, sequence_length=1)` state (no audio prompt;
  model's base voice). Invalid/missing `<|style|>` → ERROR log + `speaker_<LANG>` (base)
  → BUILT-IN voice. All profile loads wrapped in try/except so a missing audio file NEVER crashes; unknown/
  invalid tag → literal text. Startup failure (default model/voice) → clear error (R16). Pipecat: no usable
  state → `ErrorFrame`; else continue with fallback.

## 9. Testing strategy
- `test_preprocessing.py`: R1 (diacritics/nbsp/html/math/ligature-preserve + regression), R2–R4,
  R11 (en+fr+experimental-warning), R20 (emoji strip/describe + marker-untouched), R21 (normalizer toggle),
  R22 (numbers wired), segmentation protects `<|...|>` + decimals.
- `test_models.py`: `ModelCache` load-once, LRU, idle, lock; `language_to_model` map (+ drift check).
- `test_voicepacks.py` (NEW): `VoicePackIndex` scan, miss→rescan, `<|rescan|>`; file layout.
- `test_voice_style.py`: R5–R8, R14, R18 + newline reset + invalid→default fallback + malformed→literal
  + startup validation + sidecar per-language + lang-switch re-derivation. Mock `get_state_for_audio_prompt`
  + fake `ModelCache` + index fixture.
- `test_pipecat_service.py`: mocked; `run_tts` yields frames; `<|lang|>` switches model; markers parsed;
  concurrent calls serialize.
- `test_generate_stream_v2.py`: `--dry`; mocked `--pcm-out`; subprocess R16 fail-fast test (non-zero
  exit, stderr, no file); optional `@skipif(no_hf)` real run.

## 10. Dependencies
- `pocket-tts`, `torch`. `emoji` (for R20; graceful fallback if absent). `pipecat-ai` (or
  `pipecat-ai[pocket-tts]`) for R10. Verify pipecat API + pocket-tts language list vs installed versions
  (research verification tasks).

## 11. Migration
- `generate_stream.py` untouched; `generate_stream_v2.py` new. `<|pause|>` text works. Legacy flags
  removed with documented rationale (R13).
