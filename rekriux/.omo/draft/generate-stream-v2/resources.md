# Resources — `generate-stream-v2`

> Navigation hub for the plan. Links, not copies. See the linked sources for full detail.

## Runtime & Debugging

- **Run v2 (planned CLI, mirrors current):** `python generate_stream_v2.py "text" -o out.wav -v alba -l french_24l`
- **Dry-run (chunking only, no model):** `--dry` / `--print-chunks` style flags (preserve from current script).
- **Existing official CLI (reference):** `uv run pocket-tts generate` and `uv run pocket-tts serve` (see AGENTS.md "Common Commands").
- **Pipecat run:** requires `pip install "pipecat-ai[pocket-tts]"`; run a small pipeline script (to be added under `examples/`).
- **Model load blocks on first use** — weights + voice prompts download from HuggingFace and cache locally (`download_if_necessary`).
- **Logging:** `logging.basicConfig(level=INFO)`; `--quiet` suppresses INFO.

## Testing

- **Official repo tests:** `uv run pytest -n 3 -v` (AGENTS.md). Doc examples covered by `tests/test_documentation_examples.py`.
- **rekriux needs its own `tests/`** (new) — unit tests for `preprocessing` (normalization, segmentation, chunking, pause parsing, style-marker parsing) and the pipecat service. See tasks.

## Architecture & Design

### Local `pocket_tts` API (AGENTS.md §Project Overview / Important Implementation Details)
- `TTSModel.load_model(language=, quantize=, temp=, lsd_decode_steps=, noise_clamp=, eos_threshold=)`
- `model.get_state_for_audio_prompt(voice)` → voice **state** (kvcache). `.safetensors` = fast disk read; `.wav`/`.mp3`/hf URL = re-encode (slower).
- `export_model_state(state, path)` → cache a voice state to `.safetensors`.
- `model.generate_audio_stream(model_state, text_to_generate, frames_after_eos=, max_tokens=, copy_state=)` → generator of **1-D float32 tensors in [-1,1] at `model.sample_rate`**.
- `model.sample_rate`, `StreamingWAVWriter` (file output).
- Streaming architecture: every module is a `StatefulModule` maintaining KV cache; `copy_state=True` keeps the cached voice state unmutated across generations.

### Comparison target — danneauxs `Pocket-TTS-Spokenword` `preprocessing/`
- Module index: https://github.com/danneauxs/Pocket-TTS-Spokenword/tree/main/pocket_tts/preprocessing
- `chunker.py` (`SmartChunker`, sentence/paragraph modes, word-count): https://raw.githubusercontent.com/danneauxs/Pocket-TTS-Spokenword/main/pocket_tts/preprocessing/chunker.py
- `text_normalizer.py` (Unicode→ASCII): https://raw.githubusercontent.com/danneauxs/Pocket-TTS-Spokenword/main/pocket_tts/preprocessing/text_normalizer.py
- `structure_detector.py` (`segment_sentences`): https://raw.githubusercontent.com/danneauxs/Pocket-TTS-Spokenword/main/pocket_tts/preprocessing/structure_detector.py
- `contraction_expander.py` (EN-only): https://raw.githubusercontent.com/danneauxs/Pocket-TTS-Spokenword/main/pocket_tts/preprocessing/contraction_expander.py
- `pause_injector.py` (`[Xs]` markers): https://raw.githubusercontent.com/danneauxs/Pocket-TTS-Spokenword/main/pocket_tts/preprocessing/pause_injector.py
- `schema.py` (dataclasses): https://raw.githubusercontent.com/danneauxs/Pocket-TTS-Spokenword/main/pocket_tts/preprocessing/schema.py
- Full README: https://github.com/danneauxs/Pocket-TTS-Spokenword

### Pipecat reference service (full source reviewed)
- `PocketTTSService`: https://github.com/pipecat-ai/pipecat/blob/main/src/pipecat/services/pocket_tts/tts.py
  - Streaming via `generate_audio_stream(..., copy_state=True)` + `_stream_audio_frames_from_iterator`.
  - Runtime voice switch: `_update_settings` invalidates cached `_voice_state`; re-derived lazily in `_get_voice_state` (via `asyncio.to_thread`).
  - Language/model fixed at load; only `voice` is runtime-updatable.
- Pipecat docs: https://docs.pipecat.ai (TTSService, Frame types, pipelines).

### Voices / weights
- Voice catalog: https://huggingface.co/kyutai/tts-voices
- pocket-tts generate docs: https://github.com/kyutai-labs/pocket-tts/tree/main/docs/generate.md

## Troubleshooting

- **AGENTS.md "Common Gotchas":** PyTorch ≥2.5 (2.4 produces wrong audio); Python 3.10–3.14; CPU-only default; **not thread-safe**; batch size 1; `torch.set_num_threads(1)`; `quantize=True` is CPU-only and raises `NotImplementedError` on CUDA; `generate_audio()` returns a tensor on the model device → call `.detach().cpu().numpy()`.
- **"I'd"→"ID" mispronunciation** → Unicode contraction expansion (text_normalizer + contraction_expander).
- **Style markers + pipecat:** voice state must be re-derived/cached per profile; generation is per-(voice,text-fragment) run with the correct cached `model_state`.
- **First-load block:** weights download from HF; ensure TOS accepted for `kyutai/pocket-tts`.

## Out of scope (excluded — see ROADMAP.md)
- Emotion analysis (DistilRoBERTa), GUI, m4b conversion, ASR quality control, chapter-aware emotion parameter mapping.
