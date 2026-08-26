# ROADMAP — `generate-stream-v2` (global cross-plan backlog)

Out-of-scope items from this plan. Never dropped; tracked here with rationale.

## Backlog
- **Emotion-driven generation** — DistilRoBERTa emotion analysis + parameter mapping
  (`emotion_analyzer.py`, `parameter_mapper.py` in danneauxs). Heavy ML feature; not requested.
  Revisit if user wants expressive/audiobook narration.
- **GUI / desktop app** — danneauxs ships a PySide GUI. Out of scope for a CLI/pipecat toolkit.
- **m4b / audiobook container conversion** — post-processing step; not part of TTS streaming.
- **ASR quality-control loop** — danneauxs re-checks generated audio via ASR. Separate concern.
- **Chapter / book / part detection** — `structure_detector` chapter markers could drive chapter-break
  pauses. Possible enhancement once base pipeline is stable.
- **Upstream the pipecat service to pipecat-ai** — user chose a LOCAL module (D4). Could upstream later
  as a contribution.
- **Auto punctuation-pause injection** — insert `<|pause:N|>` after `. ! ? ; :` with configurable
  per-punctuation durations (danneauxs `pause_injector`). Noted as optional; default OFF to keep
  behavior predictable. Candidate for v1.1.
- **Number-to-words** — `<|numbers:spell|off|>` is WIRED (parsed, no-op in v1; R22). Real expansion via
  `num2words` (en) + per-language maps (fr/de/es/it/pt) is future work; pocket-tts already handles digits
  natively, so low priority.
- **FR expansion refinement** — FR map expands acronyms/abbreviations only (M./Mme/Dr/etc.); elision reversion
  (`j'ai`→`je ai`) removed as harmful (D13/R11). Future: add more FR acronyms/abbreviations; consider IT/PT
  acronym maps; revisit DE/ES fused-contraction matcher.
- **FastAPI `/health` + `/voices` endpoints** — appeared in the deprecated first plan but has no backing
  requirement (R10 = pipecat `TTSService` only). Cut in `generate-stream-v2-rewrite` (A6). Revisit if a
  standalone HTTP service is wanted on top of the pipecat component.
