# Tasks — `generate-stream-v2`

Discrete tasks grouped into **waves**. Tasks within a wave independent & concurrent; later wave after
deps. Each task ends with verification. **Owner of shared interface `preprocessing.build_runs` is
`preprocessing/__init__.py` (T8)** — both CLI (T9) and pipecat (T11) MUST consume it.

## Wave 1 — Repo + `preprocessing/` package (independent)
- **T1** `git init` rekriux as standalone repo; add `.gitignore` (venv, `__pycache__`, `*.wav`,
  `*.safetensors`, `output.*`, `.omo/`); initial scaffold. *Verify:* `git -C rekriux rev-parse`;
  `git check-ignore` matches each pattern.
- **T2** `preprocessing/text_normalizer.py` — NFC + `html.unescape`; strip control/zero-width/BOM/
  soft-hyphen + LRM/RTL; collapse 2+ spaces; Unicode punctuation→ASCII (positional currency, `«»`→`"`);
  presentation ligatures only (`ﬁ/ﬂ`→`fi/fl`, preserve `œ/æ`); NBSP variants→space; diacritics preserved;
  math/emoji untouched; `<|normalizer:off|>` support (R1,R21). *Verify:* R1 unit tests (diacritics/nbsp/html/
  math/ligature).
- **T3** `preprocessing/segmentation.py` — hybrid splitter protecting `<|...|>` + decimals, abbrev
  guard, orphan-quote fix (R2). *Verify:* R2 unit tests.
- **T4** `preprocessing/chunker.py` — SmartChunker sentence/paragraph, max_words, respect `\n\n` (R3).
  *Verify:* R3.
- **T5** `preprocessing/contraction_expander.py` — per-language registry `CONTRACTIONS[lang]`/`ACRONYMS[lang]`
  (EN contractions full; FR acronyms/abbreviations ONLY — elision reversion REMOVED as harmful; IT/PT hook;
  DE/ES fused out-of-scope, separate matcher not shipped) (R11). `expand_(text, language)` active-lang only;
  `<|expansion:on|off|>` + `--expand-contractions` (R11). *Verify:* R11 (en contract; fr acronym `M.`→`Monsieur`,
  NO `j'ai`→`je ai`; `<|expansion:off|>` overrides; de no-op).
- **T6** `preprocessing/pause.py` — parse `<|pause(:ms)?|>` default 250 (R4). *Verify:* R4.
- **T6b** `preprocessing/emoji.py` — `apply_emoji(text, mode)` strip/describe/keep via `emoji` package
  (graceful fallback if absent); runs on audio-run text ONLY (post-marker extraction) (R20). *Verify:* R20
  (strip/describe; emoji inside `<|voice:😀|>` untouched).
- **T7b** `preprocessing/models.py` — `ModelCache` (LRU `max_models` + idle eviction + per-call lock,
  R17) + `language_to_model` map aligned with pipecat `LANGUAGE_MAP`. *Verify:* `test_models` (load-once,
  LRU, idle, lock, map incl. drift assertion).
- **T7c** `preprocessing/voicepacks.py` — `VoicePackIndex`: scan `VOICES_ROOT`, index
  `speaker_<LANG>.wav` + `<style>_<LANG>.wav`, `reload()` (R19). *Verify:* `test_voicepacks` (scan,
  miss→rescan, `<|rescan|>`).
- **T7** `preprocessing/voice_style.py` — marker parse + resolution (R5,R6,R20–R22) using
  `VoicePackIndex` + `ModelCache`; LRU voice-state cache keyed `(language, profile_path)` (R8); `<|lang|>`
  re-derives   current voice under new lang (R18); newline/voice reset (R7,D5); `<|set_emoji:MODE|>`,
  `<|expansion:on|off|>`, `<|normalizer:on|off|>`, `<|numbers:spell|off|>` toggles (R20–R22); invalid→built-in
  (unconditioned `init_states`) fallback chain with ERROR log (R14,D11); malformed→literal; `<|rescan|>` hook;
  all loads wrapped try/except (no crash on missing file). *Verify:* `test_voice_style` (R5–R8,R14,R18,R20–R22,
  newline reset, invalid→built-in via `init_states` (NOT None) producing valid audio, lang-switch re-derivation,
  sidecar per-language, emoji-marker-untouched).
- **T8** `preprocessing/__init__.py` + `_types.py` — `Run(kind, language, state, text, ms)`;
  `build_runs(text, default_voice, default_language, voices_dir, expand_contractions, model_cache,
  voicepack_index)` wiring T2→T7 (single source of truth). *Verify:* integration test on mixed
  `<|lang|>`/`<|voice|>`/`<|style|>`/`<|rescan|>` sample.

## Wave 2 — `generate_stream_v2.py` (deps T7,T7b,T7c,T8)
- **T9** `generate_stream_v2.py` CLI: keep legacy flags per R13; add `--mode`, `--max-words`,
  `--expand-contractions`, `--voices-dir`, `--pcm-out`, `--model-idle-time`, `--max-models`; startup
  validation (R16, skipped on `--dry`); generation via `ModelCache` + `VoicePackIndex` + `build_runs`
  (R9,R12,R13). *Verify:* `--dry` prints `(language, voice_id, style, text)`; mocked `--pcm-out` writes
  int16; optional `@skipif(no_hf)` real run.
- **T10** PCM sink polish: stdout buffering for live consumption; document piping to pipecat/device
  (R9). *Verify:* piped stdout valid PCM length.

## Wave 3 — Pipecat service (deps T7,T7b,T7c,T8)
- **T11** `pipecat_pocket_tts.py` — `TTSService` subclass: `ModelCache`+lock (R17), `VoicePackIndex`
  (R19), startup validation (R16), `run_tts` parses markers via `build_runs` (incl `<|lang|>`/
  `<|rescan|>`), streams frames, `ErrorFrame` on failure (R10,R14). *Verify:* mocked async test yields
  frames + switches model + concurrent calls serialize; confirm vs installed pipecat API.
- **T12** `examples/pipecat_pipeline.py` — minimal demo. *Verify:* imports + documented run.

## Wave 4 — Tests + docs + deps (deps all)
- **T13** `tests/test_preprocessing.py` — R1 (diacritics/nbsp/html/math/ligature + regression),
  R2–R4, R11 (en/fr/warning), R20 (emoji strip/describe + marker-untouched), R21, R22 (wired), no-network.
  *Verify:* pytest green.
- **T14** `tests/test_models.py` — `ModelCache` (R17). *Verify:* green.
- **T15** `tests/test_voicepacks.py` — `VoicePackIndex` (R19). *Verify:* green.
- **T16** `tests/test_voice_style.py` — R5–R8,R14,R18,R20–R22 + newline reset + invalid→built-in
  fallback + lang-switch re-derivation + sidecar + emoji-marker-untouched. *Verify:* green; LRU call-count.
- **T17** `tests/test_pipecat_service.py` — mocked; marker parse + frame yield + `<|lang|>` switch +
  concurrency. *Verify:* green.
- **T18** `tests/test_generate_stream_v2.py` — `--dry` + mocked `--pcm-out` + **subprocess R16 fail-fast
  test** (non-zero exit, stderr message, no output file); optional HF skipped. *Verify:* green.
- **T19** `README.md` (rekriux) — usage, voicepack layout, `<|voice|>`/`<|style|>`/`<|lang|>`/`<|rescan|>`
  markers, multilingual + model cache, legacy-flag removal rationale, pipecat wiring. *Verify:* docs
  example covered by T18.
- **T20** `requirements.txt` / `pyproject.toml` — add `pipecat-ai` (or `pipecat-ai[pocket-tts]`).
  *Verify:* resolves.

## Reconciliation
- T8 `build_runs` single source of truth; T9, T11 import it. After Wave 3 confirm both produce identical
  `(language, voice_id, style, text)` runs for the same input (cross-check test in T16/T18).
