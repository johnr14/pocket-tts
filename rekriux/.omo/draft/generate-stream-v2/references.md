# References (research index)

Global index of research artifacts and external dependencies for this plan.
Maintained by the research-feature phase.

## Research artifacts (`.omo/draft/generate-stream-v2/research/`)
- `danneauxs-preprocessing.md` — comparison of danneauxs `preprocessing/` vs current
  `generate_stream.py`; exactly what to adopt/vendor and what to exclude.
- `voice-style-resolution.md` — `<|voice:NAME|>` / `<|style:NAME|>` marker model: profile
  resolution, VOICES_ROOT layout, caching (LRU), persistence/reset rules, streaming run model.
- `pipecat-integration.md` — pipecat `PocketTTSService` API (verified from `main` source) +
  our extension design for a local `TTSService` subclass with inline markers.

## External dependencies / libraries
- **pocket-tts** (kyutai, local package) — `TTSModel`, `get_state_for_audio_prompt`,
  `export_model_state`, `generate_audio_stream`, `StreamingWAVWriter`. Docs: AGENTS.md,
  https://github.com/kyutai-labs/pocket-tts/tree/main/docs/generate.md
- **danneauxs/Pocket-TTS-Spokenword** — `preprocessing/` module (source links in `resources.md`).
- **pipecat** (`pipecat-ai` / `pipecat-ai[pocket-tts]`) — `TTSService`. Docs: https://docs.pipecat.ai
- **torch** — already a pocket-tts dependency; used for silence tensors + int16 conversion.

## Verification pointers
- Pipecat API symbols must be re-confirmed against the *installed* version (drift risk) — see
  `research/pipecat-integration.md` verification task.
