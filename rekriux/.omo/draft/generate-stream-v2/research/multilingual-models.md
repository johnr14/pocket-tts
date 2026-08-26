# Research: multilingual models + localization

## pocket-tts is per-language
`TTSModel.load_model(language=...)` loads a SEPARATE model per language. Short codes map to model names
(aligned with pipecat's `LANGUAGE_MAP`, verified in `research/pipecat-integration.md`):
`en`→`english`, `fr`→`french_24l`, `de`→`german_24l`, `es`→`spanish_24l`, `it`→`italian_24l`,
`pt`→`portuguese_24l`. Full model names (`english_2026-04`, `portuguese`, `italian`, …) pass through.
**Verify the short→full map against the installed pocket-tts available languages at coding time** (a
research verification task) — pocket-tts version drift could rename variants. The map is the single
source for short codes; the user's specifics are English + French.

## Voice/style states are model-bound
`get_state_for_audio_prompt` is called on a specific `TTSModel` instance, so a state is only valid with
the model that created it. Cache key = `(language, profile_path)`; generation uses
`model_for_run.language`. The `<|lang:CODE|>` marker MUST re-derive the current voice under the new
language (see `research/voice-style-resolution.md`) so the active state is always model-correct (R18).

## ModelCache (R17)
- Holds loaded `TTSModel` keyed by language.
- LRU cap `--max-models` (default 4) + idle-time eviction `--model-idle-time` (default 300 s).
- Lazy eviction on access (no background thread): pocket-tts is NOT thread-safe; generation is
  single-threaded in the CLI. In pipecat, a per-call `asyncio.Lock` serializes overlapping `run_tts`
  invocations on the same model (concurrent pipecat requests would otherwise race on one `TTSModel`).
- `ModelCache.get` is SYNC; pipecat callers wrap loads in `asyncio.to_thread` (matches the reference).
- Each `load_model` may download weights (blocks). Startup validation (R16) loads default model + derives
  default voice state; failure → clear error before streaming.

## Sidecar naming is per-language (resolves review finding)
With the voicepack layout `speaker_<LANG>.wav`, the `.safetensors` sidecar is
`speaker_<LANG>.safetensors` — naturally per-language, so an FR-derived state is never reused for EN.
On-disk sidecars are only created for local files that exist on disk (not for predefined HF voices).

## Normalizer vs contraction localization (user question)
- **`text_normalizer` (Unicode→ASCII) is UNIVERSAL** — applies to all languages (smart quotes, dashes,
  fractions, currency). One global function. `«»` are overridden to ASCII double quote `"` (not `<<`/
  `>>`) for natural pronunciation — a small customization vs the danneauxs original.
- **`contraction_expander` NEEDS localization.** English map from danneauxs. French map (experimental):
  elisions — `j'ai`→`je ai`, `c'est`→`ce est`, `qu'il`→`que il`, `n'est`→`ne est`, `s'il`→`si il`,
  `l'homme`→`le homme`, `d'`→`de`, `s'`→`se`, `m'`→`me`, `t'`→`te`. Registry `CONTRACTIONS[lang]`;
  `expand_contractions(text, lang)`. Default OFF; only when the active language has a map AND
  `--expand-contractions` is set. FR map marked experimental.

## Invalid marker fallback (D7)
- Invalid `<|voice:X|>` → warn + DEFAULT voice.
- Invalid/missing `<|style:X|>` → warn + `speaker_<LANG>.wav` (base of current voice) → DEFAULT voice.
- Unknown/invalid tag → literal text.
