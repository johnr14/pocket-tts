# sub-cli — generate_stream_v2.py CLI

Context: `generate_stream_v2.py` (console `pocket-tts-stream`) wires the preprocessing pipeline to
pocket-tts `TTSModel.generate_audio_stream`, with per-run voicepack resolution, built-in fallback,
and stdout/stdout-PCM streaming. Replaces the user's `generate_stream.py` markers with the richer set.

Deliverables: `pocket_tts_stream/cli.py` (`generate_stream_v2`), `tts_run.py` (per-run runner).

## Waves
### Wave 3 — CLI
- [ ] 9. `tts_run.py`: `build_runs(text, voice_id, style, language, voices_dir, voicepack_index,
  emoji_mode, expand, normalize, spell, temperature, noise_clamp, eos_threshold, frames_after_eos,
  max_tokens, seed, quantize)` → list[`Run`]. Calls `preprocessing.pipeline` (R3).
- [ ] 10. Per-run runner (R14/R15/R21): resolve `voice_id`→`VoicepackIndex`; if audio present →
  `get_state_for_audio_prompt(path)`; **export `.safetensors` sidecar** next to source WAV with same
  stem+lang (`speaker_fr.wav` → `speaker_fr.safetensors`) (R8); ELSE built-in =
  `init_states(model.flow_lm, batch_size=1, sequence_length=1)` from `pocket_tts.modules.stateful_module`,
  log ERROR, continue (D11 — MUST NOT call `get_state_for_audio_prompt(None)`). `<|lang|>` re-derives
  voice from `VoicepackIndex` for the new language (R17). `copy_state=True`; concatenate runs; double-space pad.
- [ ] 11. `cli.py` Typer app: positional `text` (or `--text-file`); `-v/--voice`, `-l/--language`,
  `--style`, `--lsd-decode-steps`, `--temperature`, `--noise-clamp`, `--eos-threshold`,
  `--frames-after-eos`, `--max-tokens`, `--quantize`, `--seed`, `--quiet`, `--print-chunks`, `--dry`;
  NEW `--emoji-mode {describe,strip,keep}` (default describe), `--no-normalize`, `--expand-contractions`,
  `--no-expand-contractions`, `--voices-dir`. REMOVED `-c/--chunk-size`, `--no-copy-state`, `--reset-every` (R13).
- [ ] 12. Output: default WAV to stdout; `--pcm-out` raw int16 PCM (channels=1, 24000);
  `--dry` prints resolved runs (voice/lang/style/markers) without model load.
- [ ] 13. Resolve default voice through `voice_style.resolve_default(voice_id, voices_dir, language)`
  (R16/design §6): `None`→built-in; path→load; missing→built-in + ERROR. Startup validation goes
  through this resolver (Metis-flagged: must not bypass resolver).

## Dependencies
Depends on sub-foundation, sub-preprocessing.

## Verification
- **`tests/test_cli.py`**:
  - `test_dry_run`: subprocess `python generate_stream_v2.py "hello <|voice:alex|>" --dry`;
    assert stdout contains "voice_id=alex" and no model load (no torch import).
  - `test_builtin_run`: subprocess `python generate_stream_v2.py "hi" -l fr`;
    assert WAV header in stdout (starts with `RIFF`); assert non-empty audio.
  - `test_missing_voice_fallback`: create temp voices dir without `alex/speaker_fr.wav`;
    run `python generate_stream_v2.py "hi" -v alex -l fr`; assert ERROR in stderr, WAV in stdout (built-in, D11).
  - `test_lang_bad`: subprocess `python generate_stream_v2.py "<|lang:zz|>hi" -l en`;
    assert exit code 0, WAV in stdout (prev lang kept, G1).
- **`tests/test_tts_run.py`**:
  - `test_build_runs_signature`: assert `build_runs` accepts all Run fields; mock `ModelCache`.
  - `test_init_states_fallback`: mock `VoicepackIndex.resolve` → None; assert `init_states` called,
    not `get_state_for_audio_prompt(None)` (D11).
- `ruff` clean; `pytest -n 3` passes.

## Metis guardrails
- D11 init_states (never None-call); missing audio → log + continue.
- G1/G2 lang re-derivation; voice persists, style resets on `\n`.
- Startup MUST use resolver (no bypass).
