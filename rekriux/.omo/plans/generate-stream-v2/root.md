# generate-stream-v2 — Work Plan (LOCKED, under .omo)

TL;DR: Standalone multilingual TTS streaming toolkit on kyutai `pocket-tts` (repo `rekriux/),
augmenting the user's `generate_stream.py`. Adds (1) a `preprocessing/` package
(text normalization, emoji, control markers `<|voice|>`/`<|style|>`/`<|lang|>`/`<|pause|>`/`<|rescan|>`/control tags),
(2) `generate_stream_v2.py` CLI with voicepack management + built-in fallback,
(3) `pipecat_pocket_tts.py` local streaming service, (4) `voices/` voicepack collection.

Source SPEC (read-only, traceable): `.omo/draft/generate-stream-v2/` (root.md, spec/requirements.md,
spec/design.md, spec/tasks.md, research/*). This plan is the executable translation of that SPEC.

## Scope
- IN: en/fr preprocessing (full). de/es/it/pt preprocessing = proxy + control tags only (wired, minimal maps).
- IN: dynamic per-run voice/style/lang, `<|pause:MS|>`, `<|rescan|>`, emoji `<|set_emoji:...|>`,
  `<|expansion:on|off|>`, `<|normalizer:on|off|>`, `<|numbers:spell|off|>` (wired, no-op v1).
- IN: built-in no-clone fallback via `init_states` (never crash on missing audio).
- OUT: num2words `spell` real implementation, cross-language voice transfer, GPU path changes, batching.

## Cross-cutting decisions (Metis guardrails encoded)
- D11 Built-in fallback MUST use `init_states(model.flow_lm, batch_size=1, sequence_length=1)`
  from `pocket_tts.modules.stateful_module`. MUST NOT call `get_state_for_audio_prompt(None)`
  (raises AttributeError on None.unsqueeze at tts_model.py:890). Missing audio → ERROR log + continue.
- G1 Marker scan MUST be a single left-to-right pass with payload regex `[^|]*`. Bare/unknown markers
  and `<|lang:BAD|>` MUST emit literally / keep previous language + ERROR (never raise).
- G2 Voice persists across runs in one session; style resets on `\n` (D5). `<|lang|>` re-derives voice
  for the new language (R14/R17). Per-language model via `language_to_model`
  (en=english, fr=french_24l, de=german_24l, es=spanish_24l, it=italian, pt=portuguese).
- G3 Emoji: post-marker extraction; never strip inside `<|...|>`. Default `--emoji-mode describe`.
  ZWJ (U+200D) preserved; only U+200B/U+200C stripped (R1).
- G4 FR expansion = acronyms/abbreviations only (M.→Monsieur, Mme→Madame, Dr→Docteur, etc.);
  elision reversion REMOVED (harmful). EN = full contractions + double + informal.
- G5 Double-space padding before every audio run (prosody reset); single spaces inside a run.

## Global critical path
foundation (pyproject, paths, model_cache) -> preprocessing package -> CLI wiring -> server + voices.
First executable checkpoint: `generate_stream_v2.py` end-to-end with built-in voice (no voicepack).

## Sub-plans (checkbox tasks are the worker's checklist)
- `sub-foundation.md` — packaging, paths, ModelCache, Run dataclass.
- `sub-preprocessing.md` — preprocessing package: normalization, emoji, markers, expansion.
- `sub-cli.md` — `generate_stream_v2.py` CLI + voicepack resolution + fallback.
- `sub-server.md` — `pipecat_pocket_tts.py` service + `voices/` collection.

## Verification entry points
- Unit: preprocessing (normalization, marker scan, emoji, lang fallback, init_states fallback).
- CLI smoke: `python generate_stream_v2.py "hello <|voice:alex|>" --dry` and a real built-in run.
- Server smoke: start `pipecat_pocket_tts.py`, ws connect, receive PCM frames for a short prompt.
- Lint/format: `ruff` (line 100, LF) before commit; `pytest -n 3`.
