# CHANGELOG — generate-stream-v2

## 2026-08-26 — Promote to `generate-stream-v2-rewrite` (locked)

- Rebuilt the work plan under `.omo/plans/generate-stream-v2-rewrite/` to the spec-promote decision-complete
  standard (metis-analysis.md + root.md with EARS traceability matrix + 5 sub-plans, 25 globally-unique tasks
  T1–T25 with `[REQ:]`/`[GUARD:]` tags, inline EARS + acceptance criteria + Must-NOT-Have on HIGH-tier tasks).
- Deprecated the first locked plan `.omo/plans/generate-stream-v2/` (see its `DEPRECATED.md`); retained as history.
- Review: Momus APPROVED (7 minor fixes); 4-perspective REJECTED (1 BLOCKER + 3 HIGH + 4 MEDIUM) — all folded in:
  Run ownership fixed to `pocket_tts_stream/state.py`; `build_runs` signature gained `emoji_mode`/`normalize_on`/
  `numbers_spell`; server filename reconciled to `pocket_tts_stream/server.py` + `examples/pipecat_pipeline.py`;
  `--voice`/`--language` enumerated; wave labels corrected to match the dependency graph; sidecar semantics + LRU
  ≥16 clarified; R15 encoded as Must-NOT-Have on T12/T14; `pocket-tts>=2.1.0` pinned.
- ROADMAP: added FastAPI `/health` + `/voices` as a future item (cut from scope, A6).
