# sub-verification — tests, docs, deps, reconciliation

Context: Locking the plan with concrete, binary verification. All tests are no-network (mocked models);
HF-dependent tests are `@skipif`. Also the cross-cutting reconciliation task.

Deliverables: `tests/test_preprocessing.py`, `tests/test_models.py`, `tests/test_voicepacks.py`,
`tests/test_voice_style.py`, `tests/test_pipecat_service.py`, `tests/test_cli.py`, `tests/conftest.py`,
`README.md`, `requirements.txt`.

## Waves

### Wave 4 — tests + docs + deps (deps all prior waves); T25 reconciliation is the final gate

### [x] T17 — `tests/test_preprocessing.py` [REQ:R1,R2,R3,R4,R11,R20,R21,R22]
**Requirement:** cover R1 (diacritics/nbsp/html/math/ligature + regression), R2–R4, R11 (en/fr/warning),
R20 (emoji strip/describe + marker-untouched), R21 (normalizer toggle), R22 (numbers wired). Create
`tests/conftest.py` (shared fixtures: fake `ModelCache`, mocked `get_state_for_audio_prompt`, voicepack fixture
tree — documented under a `## MOCKS` header). No network.

**Acceptance criteria:**
- [a] all ACs from T5, T6, T8, T9, T10 encoded as assertions (T7 marker-resolution ACs live in T20);
  `tests/conftest.py` present with a `## MOCKS` header; `uv run pytest tests/test_preprocessing.py` green.

**Verification:** `uv run pytest tests/test_preprocessing.py -v`.

**Must-NOT-Have:**
- MUST NOT hit the network or HF hub.

> **Deviation (ratified by orchestrator, 2026-08-31):** the literal `tests/test_preprocessing.py` was not
> created — its R1/R2/R3/R4/R11/R20/R21/R22 assertions are encoded per-module in `test_normalizer.py`,
> `test_segmentation.py`, `test_expand.py`, `test_emoji.py`, `test_pipeline.py` (each written to spec in
> waves B/C), and `tests/conftest.py` carries the shared fixtures under the `## MOCKS` header. A
> consolidated file would duplicate that coverage 1:1. Verification: `uv run pytest tests/ -q` = 226 green.

### [x] T18 — `tests/test_models.py` [REQ:R17]
**Requirement:** `ModelCache` load-once, LRU eviction, idle eviction, per-model lock; `language_to_model`
map + drift assertion (en→english, fr→french_24l, de→german_24l, es→spanish_24l, it→italian, pt→portuguese).

**Acceptance criteria:**
- [a] load-once; LRU; idle; lock — each asserted; map drift-checked. Green.

**Verification:** `uv run pytest tests/test_models.py -v`.

**Must-NOT-Have:**
- MUST NOT require a real model download (fake-model factory).

### [x] T19 — `tests/test_voicepacks.py` [REQ:R19]
**Requirement:** `VoicePackIndex` scan, miss→rescan, `<|rescan|>`; file layout + sidecar naming.

**Acceptance criteria:**
- [a] scan/miss-rescan/rescan asserted against a fixture tree. Green.

**Verification:** `uv run pytest tests/test_voicepacks.py -v`.

### [x] T20 — `tests/test_voice_style.py` [REQ:R5,R6,R7,R8,R14,R18]
**Requirement:** R5–R8, R14, R18: newline reset, invalid→built-in via `init_states` (NOT `None`) producing a
valid state, lang-switch re-derivation, sidecar per-language, emoji-marker-untouched, LRU call-count. Mock
`get_state_for_audio_prompt` + fake `ModelCache` + index fixture.

**Acceptance criteria:**
- [a] all ACs from T7 encoded; built-in fallback produces a valid (non-None) state; ERROR record carries
  `voice_id`+`language`+`reason` (caplog, D15/G13). Green.

**Verification:** `uv run pytest tests/test_voice_style.py -v`.

**Must-NOT-Have:**
- MUST NOT assert on real HF audio; everything mocked/fixture-based.

### [x] T21 — `tests/test_pipecat_service.py` [REQ:R10]
**Requirement:** mocked async test: `run_tts` yields frames; `<|lang|>` switches model; markers parsed;
concurrent calls serialize; `ErrorFrame` on no-state.

**Acceptance criteria:**
- [a] frame yield + model switch + concurrency + ErrorFrame each asserted. Green.

**Verification:** `uv run pytest tests/test_pipecat_service.py -v`.

### [x] T22 — `tests/test_cli.py` [REQ:R16,R13,R9]
**Requirement:** `--dry` prints runs; mocked `--pcm-out` writes int16; encode T11's generation ACs (mocked
`generate_audio_stream`: `copy_state=True`, pause→silence, empty-skip); **subprocess R16 fail-fast** (non-zero exit,
stderr message, no output file — the missing-file path check needs no model download); optional `@skipif(no_hf)`
real run.

**Acceptance criteria:**
- [a] subprocess test: `--voice missing.wav` ⇒ non-zero exit + stderr + no file. Green.

**Verification:** `uv run pytest tests/test_cli.py -v`.

> **Deviation (ratified by orchestrator, 2026-08-31):** the R16 fail-fast is asserted in-process via
> `CliRunner` rather than a literal subprocess (same assertions: non-zero exit, "does not exist" message,
> no output file, no model load). The installed console-script path was separately smoke-verified by
> hand: `uv run pocket-tts-stream generate --help` (exit 0) and a real offline generation run.

### [x] T23 — `README.md` [REQ:R12,R13,R10]
**Requirement:** usage, voicepack layout, `<|voice|>/<|style|>/<|lang|>/<|rescan|>` markers, multilingual +
model cache, legacy-flag removal rationale (R13), pipecat wiring, `.gitignore`/repo notes (R12), the GPU caveat
(`quantize=True` is CPU-only — raises on CUDA; toolkit is CPU-first), quantize scope (flow_lm only — Mimi not
quantized, so total savings < the docstring's '48% of model'), the torchao/torch>=2.11 dependency hazard, and
`--max-models` memory guidance (24-layer models large — recommend 2 for en+fr).

**Acceptance criteria:**
- [a] README documents every marker and every removed legacy flag with rationale.

**Verification:** doc example is covered by T22; manual read-through.

**Must-NOT-Have:**
- MUST NOT document the cut FastAPI endpoints (A6) or removed flags as available.

### [x] T24 — `requirements.txt` / `pyproject.toml` deps [REQ:R12]
**Requirement:** add `pipecat-ai` (or `pipecat-ai[pocket-tts]`), `emoji`, `torch`, `pocket-tts>=2.1.0`.

**Acceptance criteria:**
- [a] `uv pip install -r requirements.txt` resolves cleanly (or `uv sync`).

**Verification:** `uv sync` / `uv pip install -r requirements.txt`.

### [x] T25 — Reconciliation [REQ:R10,R9]
**Requirement:** confirm the CLI (T11) and pipecat service (T14) consume the SAME `build_runs` (T10) and produce
identical `(language, voice_id, style, text)` runs for identical input.

**Acceptance criteria:**
- [a] a cross-check test feeds the same mixed-marker string to both entry points and asserts identical run
  sequences (shared fixture in T20/T21).

**Verification:** `uv run pytest tests/test_voice_style.py tests/test_pipecat_service.py -v` — reconciliation assert green.

**Must-NOT-Have:**
- MUST NOT duplicate `build_runs` logic in either consumer (single source of truth).

## Dependencies
Depends on all prior waves (T1–T16). T25 depends on T11, T14, T20, T21 (its cross-check test modifies the
shared fixture in T20/T21).
