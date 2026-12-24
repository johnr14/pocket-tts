# sub-server — pipecat `TTSService` + `voices/`

Context: Local pipecat `TTSService` subclass mirroring the official `PocketTTSService` streaming pattern,
sharing `build_runs` + `ModelCache` + `VoicePackIndex` with the CLI. No FastAPI app (A6: cut → ROADMAP).

Deliverables: `pocket_tts_stream/server.py`, `examples/pipecat_pipeline.py`, `voices/README.md`.

## Waves

### Wave 3 — server (deps T1–T10, parallel with CLI)

### [x] T14 — `pocket_tts_stream/server.py` (pipecat `TTSService`) [REQ:R10,R17,R19] [GUARD:G7]
**Requirement (THE pipecat service SHALL):** subclass `TTSService`; `run_tts(text, context_id)` calls
`build_runs(...)` and, per run, `model = self._model_cache.get(run.language)` (serialized by a per-model
`asyncio.Lock` — G7) and streams `generate_audio_stream(run.state, "  " + run.text + "  ", copy_state=True)`
in `asyncio.to_thread`; converts float32 `[-1,1]` → int16 PCM; yields via `_stream_audio_frames_from_iterator` /
`TTSAudioRawFrame`; `stop_ttfb_metrics` once after first frame; pauses → silence frames; `try/except` →
`ErrorFrame` (only when NO usable state — R14). Parses identical markers (R5–R8, R17, R19). `language`/`model`
switch per run via `ModelCache`; `voice` runtime-updatable.

**Acceptance criteria:**
- [a] `run_tts("<|lang:fr|><|voice:alba|> hi")` uses the FR model + `voices/alba/speaker_fr.wav` (mocked)
- [b] concurrent `run_tts` calls on the same model serialize (lock held) — G7
- [c] no usable state → `ErrorFrame` (never an unhandled exception) — R14

**Verification:** `uv run pytest tests/test_pipecat_service.py -v` — expect 3/3 pass.

**Must-NOT-Have:**
- MUST NOT subclass `FrameProcessor` (R10 requires `TTSService`) — A5
- MUST NOT reload model weights per run (shared `ModelCache`) — R10
- MUST NOT spawn a background thread (G7)
- MUST NOT implement emotion analysis, GUI, m4b, or ASR (R15)

### [x] T15 — `examples/pipecat_pipeline.py` [REQ:R10]
**Requirement:** a minimal runnable pipecat pipeline wiring the service to a text source and an audio output;
documented in the file header.

**Acceptance criteria:**
- [a] `python examples/pipecat_pipeline.py --help` imports and lists usage without error.

**Verification:** `uv run python -c "import ast; ast.parse(open('examples/pipecat_pipeline.py').read())"` + `--help` smoke.

**Must-NOT-Have:**
- MUST NOT require network/HF at import time.

### [x] T16 — `voices/` skeleton [REQ:R19]
**Requirement:** create `voices/` with `README.md` documenting `VOICES_ROOT/<voice_id>/speaker_<LANG>.wav` +
`<style>_<LANG>.wav` layout and the `.safetensors` sidecar convention.

**Acceptance criteria:**
- [a] `voices/README.md` exists and documents the layout (speaker + style + sidecar).

**Verification:** `test -f voices/README.md`.

**Must-NOT-Have:**
- MUST NOT commit any `.wav`/`.safetensors` files (R12 `.gitignore`).

## Dependencies
Depends on sub-foundation (T1–T4) and sub-preprocessing (T5–T10).
