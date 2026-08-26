# Metis Analysis — generate-stream-v2-rewrite

> Pre-generation analysis of `.omo/draft/generate-stream-v2/` (root.md, spec/requirements.md R1–R22,
> spec/design.md, spec/tasks.md, research/*, references.md, ROADMAP.md) and the deprecated
> `.omo/plans/generate-stream-v2/`. This rebuild supersedes the thin first plan; the SPEC is the
> audit trail and is treated as authoritative wherever the two conflict.

## Hidden Intentions
- [H1] The spec never states that voicepack files carry `.safetensors` sidecars NEXT TO the source
  with the same stem **and language suffix** (`speaker_fr.wav` → `speaker_fr.safetensors`); R8 states it.
  Plan task T7 MUST encode per-language sidecar naming (never cross-language reuse).
- [H2] The spec implies, but does not state, that generation parameters (`--temperature`,
  `--noise-clamp`, `--eos-threshold`, …) are CLI/stream-level and NOT `Run` fields. The deprecated
  plan's `Run` wrongly carried them. Resolved: `Run` carries only `(kind, language, state, voice_id,
  style, text, ms)`; gen params stay on the CLI (R13, R9).
- [H3] The spec implies a single source of truth for markers (`build_runs`), but does not state that
  the CLI and the pipecat service MUST produce identical runs for identical input. Encoded as the
  reconciliation task T25.
- [H4] `--dry` must skip model load + startup validation (R16) — implies the whole startup path is
  behind a flag, which is easy to get wrong. Encoded in T12.

## Ambiguities Resolved
- [A1] **Module layout split** (design §1 lists `normalizer.py/markers.py/pipeline.py`; tasks.md lists
  `text_normalizer.py/segmentation.py/voice_style.py/…`). RESOLVED: canonical layout below
  (`normalizer.py`, `segmentation.py`, `chunker.py`, `pause.py`, `expand.py`, `emoji.py`, `markers.py`,
  `pipeline.py`, `_types.py` under `preprocessing/`; `paths/model_cache/state/tts_run/cli/server` under
  `pocket_tts_stream/`). design §1 wins for names; segmentation/pause pulled in from tasks.md.
- [A2] **`Run` dataclass shape.** RESOLVED: `Run(kind, language, state, voice_id, style, text, ms)` with
  `kind ∈ {audio, pause}`; `language/state=None` for pauses. Gen params excluded (H2).
- [A3] **`build_runs` signature.** RESOLVED: `build_runs(text, default_voice, default_style,
  default_language, voices_dir, expand_contractions, model_cache, voicepack_index, emoji_mode="describe",
  normalize_on=True, numbers_spell=False) -> list[Run]`.
- [A4] **`max_words` default.** RESOLVED: 60 (R3). The deprecated plan's 200 is rejected.
- [A5] **Pipecat base class.** RESOLVED: `TTSService` subclass (R10), NOT `FrameProcessor`
  (deprecated plan error).
- [A6] **FastAPI `/health` + `/voices` endpoints.** RESOLVED: NOT in R10; cut from plan, parked in
  ROADMAP as a future enhancement. Server deliverable = `TTSService` subclass + example pipeline only.
- [A7] **Invented flags/env.** RESOLVED: `--no-expand-contractions` and `POCKET_TTS_MODELS_DIR` cut
  (untraceable). `MODELS_DIR` stays as a module constant (design §1).
- [A8] **Wrong req-IDs** (emoji labeled R19, expand labeled R10/R11/R12, markers labeled R2/R16/R17/R18).
  RESOLVED: emoji=R20, expand=R11, markers=R5–R8/R14/R18/R19 (+control tags R20–R22).
- [A9] **Draft newer than plan + RV never ran.** RESOLVED: this rebuild re-reads the current draft and
  is gated on a 4-perspective + Momus review before lock.

## Guardrails (failure points → Must-NOT-Have)
- [G1] **Marker scan**: single left-to-right pass, payload regex `[^|]*`; bare/unknown/`<|lang:BAD|>`
  MUST emit literally / keep previous language + ERROR — never raise.
- [G2] **State semantics**: voice persists until next `<|voice|>`; style resets on `\n`; `<|lang|>`
  re-derives the current voice under the new language (D5, R18).
- [G3] **Emoji**: post-marker extraction; never strip inside `<|...|>`; ZWJ U+200D preserved; only
  U+200B/U+200C stripped (R1/R20).
- [G4] **FR expansion**: acronyms/abbreviations only (M.→Monsieur, Mme→Madame, Dr→Docteur…); elision
  reversion (`j'ai`→`je ai`) MUST be REMOVED (D13).
- [G5] **Padding**: double-space before every audio run (prosody reset); single spaces inside a run.
- [G6] **Built-in fallback**: MUST use `init_states(model.flow_lm, batch_size=1, sequence_length=1)`;
  MUST NOT call `get_state_for_audio_prompt(None)` (raises `AttributeError` on `None.unsqueeze` at
  `tts_model.py:890`).
- [G7] **Thread-safety**: no background eviction thread (pocket-tts not thread-safe); eviction is lazy
  on access; pipecat serializes per model via `asyncio.Lock`.
- [G8] **Never crash on missing audio**: every profile/voice/style load wrapped in try/except →
  built-in fallback + ERROR log; ANY input (empty/markers-only/emoji-only/whitespace) yields silence or
  a clear error, never an exception (R14).
- [G9] **Empty-run filter**: MUST filter empty/whitespace-only audio runs BEFORE `generate_audio_stream`
  (which raises `ValueError` on empty `text_to_generate`, per `tts_model.py:543`); empty text → silence, never raise.
- [G10] **Malformed-pause + sidecar-write safety**: `<|pause:MS|>` with non-numeric MS → default 250 ms + WARN;
  negative MS → clamp 0; sidecar `export_model_state` failure (read-only dir/OSError) → WARN + continue uncached;
  never crash on any of these.
- [G11] **Process/sink finalization + IO safety**: WAV writer MUST be finalized in a `try/finally`
  (`writer.finalize()` + close sink) so interrupt/Ctrl-C never leaves a truncated header; catch `BrokenPipeError`
  on stdout (consumer closed early) → exit cleanly, never a raw traceback; `ModelCache.get()` wraps `load_model`
  in `try/except (FileNotFoundError, ValueError, RuntimeError, OSError, NotImplementedError)` → ERROR with reason +
  a clear typed `ModelLoadError` the caller maps to keep-previous-language (never crash mid-run).
- [G12] **Marker-aware pipeline ordering**: markers parsed FIRST; normalization (R21 toggle) and emoji (R20 mode)
  applied PER TEXT-SEGMENT after marker extraction — so `<|normalizer:off|>` and `<|set_emoji:MODE|>` take effect
  only on the text that follows them (never on marker payloads, never on preceding text). A naive
  "normalize→emoji→markers" order makes `<|normalizer:off|>` a no-op (the toggle is parsed after normalization
  already ran).
- [G13] **Structured log contract**: every fallback ERROR log carries `voice_id`/`language`/`reason` (D15); silent
  paths (unknown/empty marker → literal, `emoji`-absent no-op) log WARN once, not silently.

## Owner decisions carried (D1–D13)
Kept verbatim from the draft root; see `root.md#Decisions`.
