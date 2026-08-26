# sub-cli — `generate_stream_v2.py` CLI + per-run runner

Context: The CLI successor to `generate_stream.py`. Consumes `build_runs` (T10) + `ModelCache` (T3) +
`VoicePackIndex` (T4) + `tts_run` (T11). Voice/style/lang resolution and built-in fallback live here.

Deliverables: `pocket_tts_stream/tts_run.py`, `pocket_tts_stream/cli.py`, `generate_stream_v2.py` shim.

## Waves

### Wave 3 — CLI (deps T1–T10, parallel with server)

### [ ] T11 — `pocket_tts_stream/tts_run.py` (per-run runner) [REQ:R9,R14] [GUARD:G9,G10]
**Requirement (WHEN executing runs, THE SYSTEM SHALL):** consume the ordered `list[Run]` from `build_runs` (T10),
where each run already carries its resolved `state`/`language`/`voice_id`/`style`; tts_run does NOT re-resolve
voice/style/lang and does NOT export sidecars — that is markers.py (T7), the single source of truth (H3/T25). Per
run: `model = model_cache.get(run.language)` (already loaded during resolution → cache hit); skip
empty/whitespace-only runs (G9); audio runs → `model.generate_audio_stream(model_state=run.state,
text_to_generate="  " + run.text + "  ", frames_after_eos=…, max_tokens=…, copy_state=True)` (G5 padding, R9);
pause runs → silence of `run.ms` (G10). `copy_state=True` on every run so cached states are never mutated (R9).
No seeding here — the CLI seeds exactly once (T12). Sink finalization lives in the CLI (T12/G11).

**Acceptance criteria:**
- [a] audio run → `generate_audio_stream(model_state=run.state, …, copy_state=True)` called with the run's state (mock assert)
- [b] pause run → silence of `run.ms`, no stream call
- [c] empty/whitespace-only run skipped, `generate_audio_stream` NOT called (G9)
- [d] a `<|lang:fr|>` run's stream call uses the FR model (from `build_runs`/cache), never the EN model (R18)

**Verification:** `uv run pytest tests/test_cli.py -v` — expect 4/4 pass.

**Must-NOT-Have:**
- MUST NOT resolve voice/style/lang or call `get_state_for_audio_prompt`/`init_states` (T7 owns resolution — H3)
- MUST NOT export `.safetensors` sidecars (T7 owns sidecar — R8)
- MUST NOT seed the RNG per-run (CLI seeds once — T12)

### [ ] T12 — `pocket_tts_stream/cli.py` (Typer app) [REQ:R9,R12,R13,R16,R20,R21,R22] [GUARD:G6,G8,G11]
**Requirement (WHEN the CLI runs, THE SYSTEM SHALL):** keep legacy flags `-v/--voice -l/--language --lsd-decode-steps --temperature
--noise-clamp --eos-threshold --frames-after-eos --max-tokens --quantize --seed --quiet --print-chunks --dry`;
ADD `--style` (default style, resets on `\n`), `--text-file PATH` (read text from file; positional `text` or `-`
for stdin), `--mode`, `--max-words` (60), `--expand-contractions`, `--emoji-mode {strip,describe,keep}` (default describe),
`--no-normalize`, `--voices-dir` (env `POCKET_TTS_VOICES_DIR`), `--pcm-out`, `--model-idle-time` (300),
`--max-models` (4); REMOVE `-c/--chunk-size`, `--no-copy-state`, `--reset-every` (documented in README, R13).
`--temperature` → `temp=` on `load_model` (D14); `--seed` → `torch.manual_seed(seed)` once at startup, guarded
`if seed is not None` (never per-run, D14).
**Startup (R16):** `index = VoicePackIndex(voices_dir); index.scan()`; `model_cache = ModelCache(...)`;
validate default-voice PATH existence first (fast-fail on a missing `--voice` file, no model download needed);
load default language model; validate default voice via the SAME resolver as runtime markers (R5 a→b→c);
failure → clear error BEFORE any sink. `--dry` skips model load/validation. Also create the
`generate_stream_v2.py` shim (imports `app` from `pocket_tts_stream.cli`) so `python generate_stream_v2.py`
works. Wrap generation in `try/finally` to `finalize()` the WAV writer + close the sink, so interrupt/Ctrl-C
never leaves a truncated header (G11).

**Acceptance criteria:**
- [a] `--voice` pointing at a missing file ⇒ non-zero exit, stderr message, no output file (subprocess test, R16)
- [b] `--dry` prints `(language, voice_id, style, text)` runs without loading a model
- [c] `--help` shows the new flag set; removed flags absent or emit a clear deprecation note (R13)
- [d] `--emoji-mode strip` and `--no-normalize` propagate to `build_runs` (R20/R21)
- [e] `<|numbers:spell|>` parses and logs 'not implemented' (R22)

**Verification:** `uv run pytest tests/test_cli.py -v` — expect 5/5 pass; optional `@skipif(no_hf)` real run.

**Must-NOT-Have:**
- MUST NOT create any output file before startup validation passes (R16) — G8
- MUST NOT implement `--no-expand-contractions` (cut, A7) or `POCKET_TTS_MODELS_DIR` (A7)
- MUST NOT treat empty input as an exception (silence or clear error — R14)
- MUST NOT implement emotion analysis, GUI, m4b conversion, or ASR (R15)

### [ ] T13 — PCM sink polish [REQ:R9] [GUARD:G11]
**Requirement (WHEN writing PCM, THE SYSTEM SHALL):** write 1-D int16 PCM (channels=1, 24000 Hz) to stdout for
live consumption; buffer stdout for streaming (no partial-frame flushes); catch `BrokenPipeError` on stdout
(consumer closed early) → exit cleanly, never a raw traceback (G11); document piping to pipecat/device.

**Acceptance criteria:**
- [a] `--pcm-out` writes valid int16 PCM to stdout; byte length is a multiple of 2
- [b] piped stdout is a valid PCM stream (length test)

**Verification:** `uv run pytest tests/test_cli.py -v` — expect 2/2 pass.

**Must-NOT-Have:**
- MUST NOT emit float32 bytes on the PCM path (must be int16)
- MUST NOT emit a raw `BrokenPipeError` traceback when the consumer closes early (catch + clean exit — G11)

## Dependencies
Depends on sub-foundation (T1–T4) and sub-preprocessing (T5–T10). T12 depends on T11; T13 depends on T12.
