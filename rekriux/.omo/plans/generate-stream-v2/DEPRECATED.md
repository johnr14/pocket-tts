# DEPRECATED — generate-stream-v2 (first locked plan)

**Status: DEPRECATED — do not execute.**

This plan was superseded by `.omo/plans/generate-stream-v2-rewrite/` (same source SPEC:
`.omo/draft/generate-stream-v2/`).

Why deprecated: it was locked without `spec-review`, lacked a `metis-analysis.md`, had no EARS
traceability matrix / acceptance criteria / `Must-NOT-Have` / global wave structure, collided task IDs,
and drifted from the spec in ~10 spots (wrong req-IDs, `FrameProcessor` vs `TTSService`, `max_words`
200 vs 60, unbacked FastAPI endpoints, invented flags/env vars).

Retained as history. Never deleted. The rewrite is the canonical executable plan.
