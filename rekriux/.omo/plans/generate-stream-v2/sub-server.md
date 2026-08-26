# sub-server — pipecat_pocket_tts.py streaming service + voices collection

Context: A local FastAPI + pipecat service exposes the same pipeline over WebSocket, yielding PCM
frames for a streaming TTS client. Also bundles a `voices/` directory with curated voicepacks
(`speaker_<LANG>.wav` + optional `<style>_<LANG>.wav`).

Deliverables: `pocket_tts_stream/server.py` (pipecat `PocketTTSProcessor`), `voices/` layout + README.

## Waves
### Wave 4 — server + voices
- [ ] 14. `voices/` skeleton: `README.md` documenting `VOICES_ROOT/<voice_id>/speaker_<LANG>.wav`
  (+ `<style>_<LANG>.wav`); include 1 reference voicepack (e.g. `alex/speaker_en.wav`,
  `alex/speaker_fr.wav`) if license permits, else document fetch from `hf://kyutai/tts-voices`.
- [ ] 15. `PocketTTSProcessor` (pipecat `FrameProcessor`): holds `ModelCache`; on text frame, run
  `build_runs`→per-run `generate_audio_stream`; emit `TTSAudioRawFrame` (24000, 1ch, int16 PCM).
- [ ] 16. WebSocket framing: pad each audio run with two spaces of silence (G5); `copy_state=True`
  across runs; handle `<|pause:MS|>` as explicit silence; flush on `<|rescan|>`/end-of-text.
- [ ] 17. Built-in fallback in server (D11): missing voicepack → `init_states(...)` + ERROR, never crash.
- [ ] 18. HTTP health + `/voices` listing (lists `VoicepackIndex` entries); FastAPI app factory
  `create_app()`.
- [ ] 19. `server.py` CLI: `uvicorn` launch with `--host/--port`, `--voices-dir`; honors env vars.
- [ ] 20. DOC: update project README + AGENTS.md with `pocket-tts-stream serve` usage, marker grammar,
  emoji/control-tag reference, and `Running on GPU` caveat from pocket-tts (quantize=CPU-only).

## Dependencies
Depends on sub-foundation, sub-preprocessing, sub-cli (reuses `build_runs`, `tts_run`).

## Verification
- **`tests/test_server.py`** (guarded by `@pytest.mark.skipif(not HAS_PIPECAT, ...)`):
  - `test_ws_smoke`: start server via `uvicorn pocket_tts_stream.server:app`; ws client sends
    `{"text": "hello <|voice:alex|>"}`; assert frames received, `len(frames) > 0`,
    first frame is `TTSAudioRawFrame` with 24000Hz, int16 PCM.
  - `test_missing_voice_fallback`: ws client sends `{"text": "hi", "voice": "nobody"}`;
    assert audio frames received (built-in) + ERROR in server log (D11).
  - `test_health`: HTTP GET `/health` → 200 `{"status": "ok"}`.
  - `test_voices_listing`: HTTP GET `/voices` → 200 JSON with voice IDs.
- **`tests/test_pocket_tts_processor.py`**:
  - `test_processor_yields_frames`: mock `ModelCache`; assert `PocketTTSProcessor` yields PCM frames
    for text input; assert double-space padding applied.
- `ruff` clean.

## Metis guardrails
- D11 init_states in server path too (not just CLI).
- G5 double-space padding per run.
- Documented marker grammar must match preprocessing (G1).
- GPU caveat: quantize CPU-only; document, do not change behavior.
