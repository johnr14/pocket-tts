# Research: pipecat `PocketTTSService` integration

Reference implementation (verified 2026-08-25 from `pipecat` `main`):
https://github.com/pipecat-ai/pipecat/blob/main/src/pipecat/services/pocket_tts/tts.py

## Confirmed API surface (from reference source + context7 corroboration)
- `from pipecat.services.tts_service import TTSService`
- `from pipecat.services.settings import TTSSettings`
- `from pipecat.frames.frames import ErrorFrame, Frame`
- `from pipecat.transcriptions.language import Language, resolve_language`
- `from pipecat.utils.types import assert_given`
- `from pipecat.utils.tracing.service_decorators import traced_tts`
- Base provides: `push_start_frame`/`push_stop_frames`, `can_generate_metrics()`,
  `start_tts_usage_metrics(text)`, `stop_ttfb_metrics()` (call ONCE after first frame),
  `_stream_audio_frames_from_iterator(iterator, in_sample_rate=, context_id=)`,
  `_update_settings(delta)`, `_warn_unhandled_updated_settings()`.
- `run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]` is the method to override.
- `TTSAudioRawFrame(audio=..., sample_rate=..., num_channels=1, context_id=...)`.

## Streaming pattern (reference)
```python
async def run_tts(self, text, context_id):
    def sync_next(it):
        try: return next(it)
        except StopIteration: return None
    async def audio_iterator(voice_state):
        stream = self._model.generate_audio_stream(voice_state, text, copy_state=True)
        while True:
            chunk = await asyncio.to_thread(sync_next, stream)
            if chunk is None: return
            yield (chunk.clamp(-1.0,1.0)*32767).to(torch.int16).numpy().tobytes()
    voice_state = await self._get_voice_state()
    async for frame in self._stream_audio_frames_from_iterator(
        audio_iterator(voice_state), in_sample_rate=self._model.sample_rate, context_id=context_id):
        await self.stop_ttfb_metrics()   # reference calls every frame; we call once after first
        yield frame
```
`generate_audio_stream` yields 1-D float32 `[-1,1]` at `model.sample_rate`; convert to int16 PCM.

## Voice switching (reference)
`_update_settings` invalidates cached `_voice_state` on `voice` change; `_get_voice_state` re-derives
lazily via `asyncio.to_thread(get_state_for_audio_prompt, voice)`. **This is exactly the caching
mechanism we extend for style markers + the multilingual `ModelCache`.**

## Our extension design (local module `pipecat_pocket_tts.py`)
1. Subclass `TTSService` (mirror structure: `Settings`, model load in `__init__`, `run_tts`, metrics).
2. Hold a `ModelCache` (R17) + voice-state LRU + `VoicePackIndex` (R19). A per-call `asyncio.Lock`
   serializes overlapping `run_tts` on the same model (pocket-tts not thread-safe).
3. In `run_tts`, parse `<|voice|>`/`<|style|>`/`<|lang|>`/`<|rescan|>` via `build_runs` (shared with the
   CLI); chain runs into one frame stream; each run uses `model_cache.get(run.language)`.
4. `voice` runtime-updatable via `_update_settings`; markers override per-run.

## IMPORTANT — language is NOT fixed at load (differs from reference)
The official `PocketTTSService` loads ONE model at init and documents "language/model cannot change."
**Our service intentionally relaxes this** (user requirement #5): `<|lang:CODE|>` switches the active
model per run via `ModelCache`. The earlier version of this research note ("language/model remain
fixed at load") is STALE and is superseded by `research/multilingual-models.md` and design §5/§7. Do
not implement the fixed-language constraint.

## Dependency / install (verification task)
- Add `pipecat-ai` (or `pipecat-ai[pocket-tts]`) to `requirements.txt`.
- **VERIFY** the symbols above against the *installed* pipecat version (`TTSService`,
  `TTSSettings`, `assert_given`, `traced_tts`, `_stream_audio_frames_from_iterator`,
  `start_tts_usage_metrics`, `TTSAudioRawFrame`). pipecat API drifts; adapt imports if names changed.
  The fetched `main` source is the design baseline, not a guarantee of the pinned release.
