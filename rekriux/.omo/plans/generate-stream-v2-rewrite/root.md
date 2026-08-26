# generate-stream-v2-rewrite — Work Plan

> Status: LOCKED (4-perspective + Momus review passed; all reviewer fixes applied). Supersedes the deprecated
> `.omo/plans/generate-stream-v2/` (see its DEPRECATED.md). Source SPEC (read-only audit trail):
> `.omo/draft/generate-stream-v2/`.

## TL;DR
Build a standalone, multilingual TTS streaming toolkit in `rekriux/` on kyutai `pocket-tts`, augmenting
the user's existing `generate_stream.py`. Delivers (1) a vendored `preprocessing/` package (Unicode
normalization, emoji handling, `<|voice|>`/`<|style|>`/`<|lang|>`/`<|pause|>`/`<|rescan|>` + control-tag
markers, per-language contraction/acronym expansion, sentence/paragraph chunking), (2) a `pocket_tts_stream/`
package (paths, `ModelCache`, `VoicePackIndex`, per-run runner, CLI, pipecat service), (3) `generate_stream_v2.py`
CLI, (4) a local `pipecat` `TTSService` subclass, and (5) a `voices/` voicepack collection — all with built-in
no-clone fallback (never crash on missing audio), unit tests, and no-network test discipline.

## Scope
- **IN**: `preprocessing/` (normalizer R1/R21, segmentation R2, chunker R3, pause R4, markers R5–R8/R14/R18/R19,
  emoji R20, expansion R11, pipeline); `pocket_tts_stream/` (paths, `ModelCache` R17, `Run`+`VoicePackIndex` R19,
  `tts_run`, `cli`, `server`); `generate_stream_v2.py` CLI (R9/R12/R13/R16); pipecat `TTSService` (R10); `voices/`
  skeleton; tests; README/requirements/pyproject.
- **OUT** (parked in `.omo/draft/ROADMAP.md`): emotion analysis, GUI, m4b, ASR, chapter/book detection, upstreaming
  the pipecat service, auto punctuation-pause injection, real `num2words` spell, cross-language voice transfer,
  GPU path changes, batching, FastAPI `/health` + `/voices` endpoints (A6).

## Decisions (owner-confirmed, from draft root; verbatim-critical items inlined)
- **D1** Markers: `<|voice:NAME|>` (index → `VOICES_ROOT/<NAME>/speaker_<LANG>.wav`, else predefined/path/`hf://`
  pass-through), `<|style:NAME|>` (`VOICES_ROOT/<current_voice_id>/<NAME>_<LANG>.wav`, fallback `speaker_<LANG>.wav`
  → default), `<|lang:CODE|>` (model switch; re-derives current voice under new lang; short codes en/fr/de/es/it/pt
  or full model name), `<|rescan|>` (re-scan voicepacks).
- **D2** Pause format: keep `<|pause(:ms)?|>` (default 250 ms); do NOT adopt `[Xs]`.
- **D3** Repo: standalone `git init` in `rekriux/`; `preprocessing/` vendored inside.
- **D4** Pipecat: local `pocket_tts_stream/server.py` + `examples/pipecat_pipeline.py` (NOT upstreamed).
- **D5** CONFIRMED: `<|voice|>` persists until next `<|voice|>`; `<|style|>` resets on `\n`; newline does NOT reset voice.
- **D6** Multilingual: each language = separate pocket-tts model; `ModelCache` (LRU max 4 + idle 300 s); states bound
  to producing language; cache key `(language, profile_id)`. Authoritative language list is `load_model`'s docstring
  (`tts_model.py:252`): `english`, `english_2026-01`, `english_2026-04`, `french_24l`, `german_24l`, `portuguese`,
  `italian`, `spanish_24l` — so `it→italian`/`pt→portuguese` (NOT `italian_24l`/`portuguese_24l`; the research note
  `multilingual-models.md` is stale and superseded). Config dir also has loadable non-docstring variants (`german`,
  `spanish`, `italian_24l`, `portuguese_24l`) reachable only via full-name pass-through.
- **D7** Failure fallback: invalid `<|voice|>` → built-in no-clone + ERROR log; invalid `<|style|>` →
  `speaker_<LANG>` then built-in + ERROR; malformed/unknown tag → literal; never crash.
- **D8** Startup: default voice + model validated at startup; failure → clear error before any streaming.
- **D9** Voicepack layout + indexing: `VOICES_ROOT/<voice_id>/speaker_<LANG>.wav` + `<voice_id>/<style>_<LANG>.wav`;
  `VoicePackIndex` scans at launch, re-scans on cache-miss + `<|rescan|>` (no file-watcher).
- **D10** Emoji: `<|set_emoji:MODE|>` (strip/describe/keep) or `--emoji-mode` (default describe); audio-run text only;
  stateful like style; `emoji` package; exotic passed through + logged.
- **D11** Built-in fallback MUST use `init_states(model.flow_lm, batch_size=1, sequence_length=1)`; MUST NOT call
  `get_state_for_audio_prompt(None)` (raises at `tts_model.py:890`).
- **D12** Toggles: `<|normalizer:on|off|>` (default on) toggles R1; `<|numbers:spell|off|>` wired no-op v1, logged.
- **D13** FR expansion = acronyms only: elision reversion (`j'ai`→`je ai`) harmful and REMOVED; FR map = M./Mme/Dr/etc.
- **D14** Generation-param wiring (verified against `tts_model.py`): load-time params `temp` (CLI `--temperature`),
  `lsd_decode_steps`, `noise_clamp`, `eos_threshold`, `quantize` are forwarded by `ModelCache` to
  `TTSModel.load_model(language=…, temp=…, lsd_decode_steps=…, noise_clamp=…, eos_threshold=…, quantize=…)` on lazy
  load, so every per-language model shares one sampling config. Stream-time params `frames_after_eos` + `max_tokens`
  are passed per-run to `generate_audio_stream(model_state=…, text_to_generate=…, frames_after_eos=…, max_tokens=…,
  copy_state=True)`. `seed` → `torch.manual_seed(seed)` once before the first run. NOTE: API kwarg is `temp`, not `temperature`.
- **D15** Failure handling + logging convention: voice/style/profile loads wrapped in
  `try/except (FileNotFoundError, ValueError, RuntimeError, AttributeError, OSError)` → built-in
  `init_states(...)` + `logger.error(...)` carrying `voice_id`/`language`/`reason` — never re-raise (R14/D7/G8).
  Degradations (sidecar write failure, `emoji` pkg absent, `numbers:spell` no-op, unknown `<|lang|>`) log WARNING and
  continue. Progress logs INFO; `--quiet` → ERROR only. Empty/whitespace-only audio runs filtered AFTER emoji strip
  and BEFORE `generate_audio_stream` (which raises `ValueError` on empty `text_to_generate`). Enforced by a
  `caplog` assertion in T20 (assert ERROR record carries `voice_id`+`language`+`reason`); silent paths — unknown/empty
  marker emitted literally, `emoji`-absent no-op — MUST log WARN once (G13).

## Cross-cutting guardrails (from metis-analysis.md)
G1–G13 as defined there; quoted in each task's Must-NOT-Have via `[GUARD:Gx]` tags. (G1 marker scan, G2 state
semantics, G3 emoji, G4 FR expansion, G5 padding, G6 init_states fallback, G7 thread-safety, G8 never-crash,
G9 empty-run filter, G10 malformed-pause/sidecar, G11 finalization+IO, G12 marker-aware pipeline, G13 structured logs.)

## Global critical path
`foundation (T1–T4) → preprocessing (T5–T10) → cli (T11–T13) ∥ server (T14–T16) → tests/docs/deps (T17–T24) → reconciliation (T25)`.
First executable checkpoint: `generate_stream_v2.py` end-to-end with the built-in (no-clone) voice.

## Sub-plans
- `sub-foundation.md` — repo scaffold, `paths.py`, `ModelCache`, `Run` + `VoicePackIndex` (T1–T4).
- `sub-preprocessing.md` — normalizer, segmentation, chunker, pause, markers, expansion, emoji, pipeline (T5–T10).
- `sub-cli.md` — per-run runner, Typer CLI, PCM sink (T11–T13).
- `sub-server.md` — pipecat `TTSService`, example pipeline, `voices/` (T14–T16).
- `sub-verification.md` — tests, README, requirements (T17–T24).

## EARS Traceability Matrix
| EARS | Summary | Task(s) | Verification |
|------|---------|---------|--------------|
| R1 | Unicode normalization (NFC/unescape/control-strip/punct→ASCII/NBSP; diacritics preserved) | T5, T17 | tests/test_preprocessing.py |
| R2 | Sentence segmentation (protect markers+decimals, abbrev guard, quote fix) | T9, T10, T17 | tests/test_preprocessing.py |
| R3 | Chunking (sentence/paragraph, max_words≈60, respect `\n\n`) | T9, T10, T17 | tests/test_preprocessing.py |
| R4 | Pause tokens (ms, default 250) | T10, T17 | tests/test_preprocessing.py |
| R5 | Voice marker resolution (index→pass-through→built-in) | T7, T20 | tests/test_voice_style.py |
| R6 | Style marker resolution (style→speaker→built-in) | T7, T20 | tests/test_voice_style.py |
| R7 | Persistence/reset (D5: style resets `\n`, voice persists) | T7, T20 | tests/test_voice_style.py |
| R8 | Caching (LRU ≥16, per-language sidecar) | T7, T20 | tests/test_voice_style.py |
| R9 | Streaming generation (per-run, copy_state=True, WAV/PCM) | T11, T12, T13, T22 | tests/test_cli.py |
| R10 | Pipecat TTSService (markers, shared cache, per-run lang) | T14, T15, T21, T23, T25 | tests/test_pipecat_service.py |
| R11 | Localized expansion (EN full, FR acronyms-only, gated) | T8, T17 | tests/test_preprocessing.py |
| R12 | Repo (.gitignore, standalone git) | T1, T2, T12, T23, T24 | `git -C rekriux status` |
| R13 | Compatibility (keep/remove legacy flags, documented) | T12, T22, T23 | tests/test_cli.py |
| R14 | Failure safety (never raise; fallback chains; literal unknown) | T7, T11, T20, T21 | tests/test_voice_style.py, test_pipecat_service.py |
| R15 | MUST NOT implement emotion/GUI/m4b/ASR | T12, T14 (Must-NOT-Have) | plan review |
| R16 | Startup validation (fail fast; `--dry` skips) | T12, T22 | tests/test_cli.py (subprocess) |
| R17 | Multilingual model cache (LRU+idle, lazy eviction, lock) | T3, T14, T18 | tests/test_models.py |
| R18 | State-language binding (re-derive under new lang) | T7, T20 | tests/test_voice_style.py |
| R19 | VoicePackIndex (scan/re-scan/rescan) | T4, T7, T14, T16, T19 | tests/test_voicepacks.py |
| R20 | Emoji handling (post-marker, strip/describe/keep) | T6, T7, T12, T17 | tests/test_preprocessing.py |
| R21 | Normalizer toggle | T5, T12, T17 | tests/test_preprocessing.py |
| R22 | Number-to-words toggle (wired, no-op v1) | T7, T12, T17 | tests/test_preprocessing.py |

> Coverage gate: every EARS requirement R1–R22 has ≥1 row. R15 is a negative constraint enforced via
> Must-NOT-Have across sub-plans (no task emits a GUI/emotion/m4b/ASR deliverable).

## Verification entry points
- Unit: `uv run pytest -n 3` (no network; mocked models; HF tests `@skipif`).
- CLI smoke: `python generate_stream_v2.py "hello <|voice:alex|>" --dry` and a real built-in run.
- Server smoke: run `examples/pipecat_pipeline.py` (wires `pocket_tts_stream/server.py`), connect WS, receive PCM frames for a short prompt.
- Lint/format: `ruff` (line 100, LF) before commit.

## Appendix — Reference Index
| Artifact | Path | Tasks |
|----------|------|-------|
| R1–R22 | .omo/draft/generate-stream-v2/spec/requirements.md | all |
| design §1 (module layout) | .omo/draft/generate-stream-v2/spec/design.md#1 | T1–T16 |
| design §4 (pipeline) | .omo/draft/generate-stream-v2/spec/design.md#4 | T7–T10 |
| design §6 (CLI) | .omo/draft/generate-stream-v2/spec/design.md#6 | T11–T13 |
| design §7 (pipecat) | .omo/draft/generate-stream-v2/spec/design.md#7 | T14–T15 |
| research/pipecat | .omo/draft/generate-stream-v2/research/pipecat-integration.md | T14–T15 |
| research/multilingual | .omo/draft/generate-stream-v2/research/multilingual-models.md | T3, T14 |
| research/voice-style | .omo/draft/generate-stream-v2/research/voice-style-resolution.md | T7 |
| research/danneauxs | .omo/draft/generate-stream-v2/research/danneauxs-preprocessing.md | T5–T10 |

## Deprecation
`.omo/plans/generate-stream-v2/` is superseded; see `DEPRECATED.md` inside it. It is retained as history,
never deleted, and must not be executed.
