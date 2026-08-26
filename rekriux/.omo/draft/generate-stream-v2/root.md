# Root — `generate-stream-v2`

## TL;DR
Build a **standalone git repo in `rekriux/`** containing an enhanced, **multilingual** TTS streaming toolkit:
1. A vendored `preprocessing/` package adapted from `danneauxs/Pocket-TTS-Spokenword`
   (`text_normalizer`, `segmentation`, `chunker`, `contraction_expander`, `pause`, `voice_style`, `models`)
   — the "what we can enhance vs your `generate_stream.py`" deliverable.
2. **`generate_stream_v2.py`** — CLI successor: Unicode normalization, robust segmentation,
   word-count paragraph-respecting chunking, dynamic `<|voice:NAME|>` / `<|style:NAME|>` / `<|lang:CODE|>`
   markers (style resets on `\n`, voice persists), fast cached profile + model loading, streaming to WAV or raw PCM.
3. **`pipecat_pocket_tts.py`** — local `pipecat` `TTSService` subclass mirroring the official
   `PocketTTSService` streaming pattern with the same inline markers + multilingual model cache.

## Scope — IN
- Vendor + adapt danneauxs `preprocessing/` (normalizer, segmentation, chunker, contraction expander).
- Keep `<|pause(:ms)?|>` parsing (default 250 ms).
- `<|voice:NAME|>` / `<|style:NAME|>` markers (research/voice-style-resolution.md); `<|style|>` resets on
  newline, `<|voice|>` persists (D5 confirmed).
- **Multilingual**: `<|lang:CODE|>` marker switches pocket-tts model per language; models cached
  (LRU + idle-time eviction) via a `ModelCache` (research/multilingual-models.md).
- **Localized text handling**: `text_normalizer` is universal (NFC, html.unescape, Unicode→ASCII,
  diacritics preserved, NBSP→space; R1); `contraction_expander` is a per-language registry (EN full, FR
  experimental + warned, IT/PT hook; DE/ES fused out-of-scope), opt-in (R11).
- **Preprocessing control tags**: `<|set_emoji:strip|describe|keep|>` (default describe), `<|expansion:on|off|>`,
  `<|normalizer:on|off|>`, `<|numbers:spell|off|>` (wired) — see R20–R22.
- **Robustness**: validate default voice at startup (fail fast); invalid voice/style marker → fall back to
  BUILT-IN (no-clone) voice + ERROR log (no crash, D11).
- Streaming output: WAV (StreamingWAVWriter) + optional raw PCM stdout for real-time/pipecat.
- Local pipecat `TTSService` subclass with markers + multilingual model cache.
- Unit tests (no network) + mocked-model tests; skip network tests without HF access.
- Repo: `git init` in `rekriux/` as standalone repo + `.gitignore` + `README.md` + deps.

## Scope — OUT (parked in ROADMAP.md)
- Emotion analysis (DistilRoBERTa) / parameter mapping.
- GUI / desktop app, m4b conversion, ASR quality control.
- Chapter/book/part detection (possible future enhancement).
- Upstreaming the pipecat service to pipecat-ai (user chose local).
- Auto punctuation-pause injection (optional, not in v1).

## Cross-cutting decisions (owner-confirmed)
- **D1 — Markers:** `<|voice:NAME|>` (interlocutor → `VOICES_ROOT/<NAME>/speaker_<LANG>.wav` or
  predefined name/path/URL pass-through), `<|style:NAME|>` (style →
  `VOICES_ROOT/<current_voice_id>/<NAME>_<LANG>.wav`, fallback `speaker_<LANG>.wav` → default),
  `<|lang:CODE|>` (language model switch; re-derives current voice under new lang; short code
  en/fr/de/es/it/pt or full model name), `<|rescan|>` (re-scan voicepacks).
- **D2 — Pause format:** keep `<|pause(:ms)?|>` (ms, default 250); do NOT adopt `[Xs]`.
- **D3 — Repo:** standalone `git init` in `rekriux/`; `preprocessing/` vendored inside.
- **D4 — Pipecat:** local `pipecat_pocket_tts.py` (not upstreamed) with markers + multilingual cache.
- **D5 — CONFIRMED:** `<|voice|>` persists until the next `<|voice|>` marker; `<|style|>` resets on the
  next newline `\n` (back to current voice's base identity). Newline does NOT reset voice.
- **D6 — Multilingual:** each language = a separate pocket-tts model; `ModelCache` (LRU max 4 + idle
  eviction default 300 s) holds loaded models; voice/style states are bound to the language that
  produced them (cache key `(language, profile_id)`).
- **D7 — Failure fallback:** invalid `<|voice|>` → BUILT-IN voice (no cloning) for active language
  via an unconditioned `init_states(model.flow_lm, batch_size=1, sequence_length=1)` state (no audio prompt;
  model's base voice) + ERROR log; invalid `<|style|>` → `speaker_<LANG>.wav` (base of current
  voice), then BUILT-IN voice + ERROR log; malformed/unknown tag → literal text (D11). Never crash on a missing
  audio file.
- **D9 — Voicepack layout + indexing:** `VOICES_ROOT/<voice_id>/speaker_<LANG>.wav` (default) and
  `<voice_id>/<style>_<LANG>.wav` (style), `LANG` = short code. A `VoicePackIndex` scans `VOICES_ROOT`
  at launch and re-scans on cache-miss + `<|rescan|>` (covers "on folder change" without a file-watcher).
- **D8 — Startup:** default voice (and its language model) validated at startup; failure → clear error
  before any streaming.

- **D10 — Emoji handling:** `<|set_emoji:MODE|>` (MODE ∈ {strip, describe, keep}) or `--emoji-mode`
  (default **describe**); applied to audio-run text ONLY (never inside `<|...|>`); stateful like style (persists
  until next `<|set_emoji|>` (or a newline); uses `emoji` package. Exotic (URLs/@mentions/CJK) passed through + logged.
- **D11 — Built-in fallback:** when a `voice_id`/`speaker_<LANG>.wav`(`.safetensors`) is unavailable, fall back
  to pocket-tts' BUILT-IN voice (no cloning) for that language — i.e. an UNCONDITIONED `init_states(model.flow_lm,
  batch_size=1, sequence_length=1)` state (NOT `get_state_for_audio_prompt(None)`, which raises) — and log an
  error; never crash on a missing audio file.
- **D12 — Normalizer + number toggles:** `<|normalizer:on|off|>` (default on) toggles R1; `<|numbers:spell|off|>`
  recognized + wired (no-op v1, logged) — number-to-words parked in ROADMAP.
- **D13 — FR expansion = acronyms only:** French elision reversion (`j'ai`→`je ai`, `l'homme`→`le homme`) is
  linguistically harmful and REMOVED; FR map expands acronyms/abbreviations (M./Mme/Dr/etc.) only. Other terms
  can be added later. EN keeps its contraction map (beneficial, not flagged).

## Global critical path
`git init` → `preprocessing/` (normalizer→segmentation→chunker→contraction→pause→models→voice_style→build_runs)
→ `generate_stream_v2.py` → `pipecat_pocket_tts.py` → tests → README/deps.
Shared interface `preprocessing.build_runs(text, default_voice, default_language, voices_dir,
expand_contractions, model_cache, voicepack_index) -> list[Run]` (Run includes `language`, `voice_id`, `style`) is
owned by
`preprocessing/__init__.py` and consumed by BOTH the CLI and the pipecat service.

## References
- Resources: `resources.md`
- Research: `research/danneauxs-preprocessing.md`, `research/voice-style-resolution.md`,
  `research/pipecat-integration.md`, `research/multilingual-models.md`, `references.md`
