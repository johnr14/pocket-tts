"""Eval runner: per-sample loop, console UX, and ``.log`` artifacts (plan todo 6).

stdout carries results only — one per-sample block per sample (streamed as
each completes with ``thread=1``; buffered and flushed in sample order after
the confirm drain pass with ``thread=2``, byte-identical either way), then
the folder ranking table (WER asc, CER tiebreak) — and stderr
carries one liveness line per stage, so ``piping > results.txt`` stays clean.
The per-sample ``.log`` is UTF-8/LF, summary-first, with stable ``key: value``
headers so ``grep``/``awk`` parse it.

Error-list items are rendered by one shared function used by both surfaces;
the terminal truncates lists to :data:`_MAX_LIST_ITEMS` with a
``... +N more (see log)`` marker, while the log keeps the full lists (it is
the record that marker points to). Word indices in the log are 1-based.

Exit codes belong to the caller (todo-7 CLI): an empty sample list raises
:class:`NoSamplesError`; bad scores still return normally (exit 0).
"""

from __future__ import annotations

import array
import hashlib
import inspect
import json
import math
import queue
import re
import sys
import threading
import time
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pocket_tts_stream.eval_harness.corpus import CLARA_PASSAGE, HARD_STRESS_PASSAGE
from pocket_tts_stream.eval_harness.metrics import Score, is_cer_language, process_text, score
from pocket_tts_stream.eval_harness.yaml_sidecar import (
    backfill_needed,
    find_sidecar,
    read_eval_state,
    write_eval_yaml,
)

if TYPE_CHECKING:
    import tqdm

    from pocket_tts_stream.eval_harness.transcribers import Transcriber

#: The optional per-unit progress callback (plan T6): called once per
#: completed bar unit with the display label ``"<name> L<level> <passage>"``
#: (``"main"`` for the main passage). ``None`` is a no-op (display-only).
ProgressFn = Callable[[str], None] | None

#: FAIL tier: a WER fraction at or above this (15.0%) is a hard fail, as is
#: any drop confirmed at a confirm seed. The comparison uses the raw
#: fraction, not the rounded display value.
FAIL_WER_ABOVE: float = 0.15

#: REVIEW tier: a WER fraction above this (10.0%) — with no FAIL-tier
#: condition — needs human review. Raw fraction, not the rounded display.
REVIEW_WER_ABOVE: float = 0.10

#: Seeds re-synthesized when a sample drops a whole sentence at seed 0
#: (draft D11: a seed-0 drop proves capability, not consistency; at drop
#: probability p, k extra seeds leave the WARN tier with probability
#: (1-p)^k).
CONFIRM_SEEDS: tuple[int, ...] = (1,)

#: The fixed validation passage identities (plan todos 6-8): ``(id, text)``
#: in level order — level 1 runs clara, level 2 adds hard-stress. Todo 8's
#: log writer and todo 10's sidecar merge depend on these exact ids.
VALIDATION_PASSAGES: tuple[tuple[str, str], ...] = (
    ("clara", CLARA_PASSAGE),
    ("hard-stress", HARD_STRESS_PASSAGE),
)

#: The pinned RNG seed for every eval synthesis (also logged in each .log).
EVAL_SEED: int = 0

#: Fingerprint schema version: bump when any fingerprinted input's meaning
#: changes (passage handling, scoring, seeds, transcriber semantics) so old
#: cached logs self-invalidate. Unversioned-dependency drift is NOT hashed;
#: this manual bump is the guard. v2 (plan todo 6): the payload gained
#: ``validation_level`` plus the two validation passages (CLARA_PASSAGE,
#: HARD_STRESS_PASSAGE) — every v1 log self-invalidates exactly once, then
#: resumes normally. v3 (plan T2): the fingerprint split into the level- and
#: passage-independent :func:`compute_eval_fingerprint` (fp_main) plus
#: per-passage :func:`compute_passage_fingerprint` fingerprints — every v2
#: log self-invalidates exactly once, then resumes normally. v4: the payloads
#: gained ``postproc`` (the ``--best-fast`` DSP chain changes the audio and
#: therefore the scores) — every v3 log self-invalidates exactly once, then
#: resumes normally.
EVAL_FINGERPRINT_VERSION: int = 4

#: Terminal error lists show at most this many items, then a "+N more" marker.
_MAX_LIST_ITEMS: int = 10

_SILENCE_NOTE = "synthesis produced no usable audio"


class NoSamplesError(ValueError):
    """run_eval got no samples; the CLI maps this to a stderr error + exit 2."""


@dataclass
class ValidationRecord:
    """One validation passage's full record (plan todo 7's result model).

    Additive to :class:`SampleResult` (todo 8 renders these; todo 10 merges
    them into sidecars — expose the data, never render it here). Field
    semantics mirror the main pass: ``score`` is the shared scoring path's
    :class:`Score`, ``verdict`` derives FAIL-first from it plus the
    per-passage confirm state, and ``confirm_seeds``/``confirm_results``
    hold the same ``seed N`` / ``clean|dropped`` shape as the main pass.
    ``wav`` is the reserved derived name
    ``<stem>-pocket_tts.<passage>.wav`` next to the kept main WAV.
    """

    passage: str
    reference_text: str
    sample: Path
    wav: Path
    transcript: str
    score: Score
    synthesis_s: float
    transcribe_s: float
    confirm_seeds: list[int] = field(default_factory=list)
    confirm_results: list[str] = field(default_factory=list)
    confirmed: bool = False
    notes: str = ""
    # Resume-only (plan todo 8): the cached log's parsed per-passage
    # ``verdict:`` value. When set, the verdict is the log's record — never
    # re-derived from the rounded parsed fractions (re-deriving could flip a
    # borderline verdict). Fresh runs leave it None and derive normally
    # (mirrors ``SampleResult.verdict_override``).
    verdict_override: str | None = None

    @property
    def verdict(self) -> str:
        """FAIL / WARN (unconfirmed drop) / REVIEW / PASS, FAIL-first."""
        if self.verdict_override is not None:
            return self.verdict_override
        if self.score.wer >= FAIL_WER_ABOVE:
            return "FAIL"
        if self.score.dropped_sentences:
            return "FAIL" if self.confirmed else "WARN"
        if self.score.wer > REVIEW_WER_ABOVE or any(
            not hit for hit in self.score.keyword_recall.values()
        ):
            return "REVIEW"
        return "PASS"


#: Verdict tier order for the worst-wins overlay (higher index = worse).
_VERDICT_TIERS: tuple[str, ...] = ("PASS", "REVIEW", "WARN", "FAIL")


def _worst_verdict(verdicts: list[str]) -> str:
    """The worst tier across ``verdicts`` (FAIL > WARN > REVIEW > PASS)."""
    return max(verdicts, key=_VERDICT_TIERS.index)


@dataclass
class SampleResult:
    """One sample's full eval record (stable contract for the todo-7 CLI)."""

    sample: Path
    name: str
    log: Path
    wav: Path
    transcript: str
    score: Score
    language: str
    seed: int
    synthesis_s: float
    transcribe_s: float
    model_size: str = "small"
    transcriber_name: str = "faster-whisper"
    warnings_no_eos: int = 0
    warnings_skipped_words: int = 0
    notes: str = ""
    # Seed-confirm record (empty/unset until a dropped sentence triggered it).
    confirm_seeds: list[int] = field(default_factory=list)
    confirm_results: list[str] = field(default_factory=list)
    confirmed: bool = False
    # Resume-only: a cached log's parsed ``verdict:`` value. When set, the
    # verdict is the log's record — never re-derived from the rounded parsed
    # fractions (re-deriving could flip a borderline verdict). Fresh runs
    # leave it None and derive normally.
    verdict_override: str | None = None
    # Validation records (plan todo 7): one per synthesized validation
    # passage, in level order. Empty on level-0 runs and rating-skipped
    # samples; full resume hits carry the hydrated records (todo 8's log
    # parser rebuilds them from the cached log's sections).
    validation: list[ValidationRecord] = field(default_factory=list)
    # True on a full resume hit of a sample whose validation ran (main
    # PASS/REVIEW with all required validation sections present in the
    # cached log): no validation re-synthesis happened and ``_cached_hit``
    # hydrated the records from the log (todo 8 closed the seam — the
    # records are the parsed log values, never re-derived). A WARN/FAIL
    # main never validated, so its resume hit leaves this False.
    validated_from_cache: bool = False
    # T5 sidecar-source rescue only: the sidecar carries no confirm detail,
    # so the stdout block renders the reduced ``confirm: cached`` line (the
    # degraded rendering ``_yaml_cached_hit``'s reduced block already uses).
    # Fresh runs and log-path hits leave it False (byte-identical renders).
    confirm_cached: bool = False
    # --print-chunks display lines (CLI ``run:``/``pause:`` format, run
    # order): filled only by a fresh main-passage synthesis when the flag is
    # on; :func:`_sample_block` prepends them to the block. Memory-only —
    # never logged or parsed — so cached hits (empty here) render
    # byte-identically with or without the flag.
    chunk_lines: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        """FAIL / WARN (unconfirmed drop) / REVIEW / PASS, FAIL-first."""
        if self.verdict_override is not None:
            return self.verdict_override
        if self.score.wer >= FAIL_WER_ABOVE:
            return "FAIL"
        if self.score.dropped_sentences:
            return "FAIL" if self.confirmed else "WARN"
        if self.score.wer > REVIEW_WER_ABOVE or any(
            not hit for hit in self.score.keyword_recall.values()
        ):
            return "REVIEW"
        return "PASS"

    @property
    def overall_wer(self) -> float:
        """Max WER across the main pass + every validation record."""
        wers = [self.score.wer, *(record.score.wer for record in self.validation)]
        return max(wers)

    @property
    def overall_cer(self) -> float:
        """Max CER across the main pass + every validation record."""
        cers = [self.score.cer, *(record.score.cer for record in self.validation)]
        return max(cers)

    @property
    def final_verdict(self) -> str:
        """Worst tier across the main verdict + every validation record."""
        return _worst_verdict([self.verdict, *(record.verdict for record in self.validation)])

    @property
    def ranking_wer_cer(self) -> tuple[float, float]:
        """Todo 8's ranking input: worst-WER with CER tiebreak (raw fractions)."""
        return self.overall_wer, self.overall_cer


def _pct(fraction: float) -> str:
    """0.042 -> "4.2%" (one decimal, the console/log percent format)."""
    return f"{fraction * 100:.1f}%"


def compute_eval_fingerprint(
    reference_text: str,
    language: str,
    model_size: str,
    transcriber_name: str,
    postproc: bool = False,
) -> str:
    """sha256 hex of the canonical JSON encoding of every resume-relevant input.

    Canonical form: ``json.dumps(..., sort_keys=True, separators=(",", ":"))``
    — a delimited encoding, never bare concatenation (``("ab", "c")`` and
    ``("a", "bc")`` must not collide). ``CONFIRM_SEEDS`` is included because
    it decides WARN vs FAIL; ``EVAL_SEED`` and the schema version pin the
    rest. Level- and passage-independent (v3, plan T2): the validation level
    and both validation passages (:data:`CLARA_PASSAGE`,
    :data:`HARD_STRESS_PASSAGE`) are NOT fingerprinted here — per-passage
    :func:`compute_passage_fingerprint` fingerprints carry them, so a level
    change no longer invalidates the main-pass cache. ``min_rating`` is
    deliberately NOT fingerprinted (selection, not scoring), and neither is
    ``--print-chunks`` (display only). ``postproc`` (v4: the ``--best-fast``
    DSP chain) IS fingerprinted — it changes the audio and therefore the
    scores. Unversioned-dependency drift is deliberately not hashed — bump
    :data:`EVAL_FINGERPRINT_VERSION` instead.
    """
    payload = {
        "reference_text": reference_text,
        "language": language,
        "model_size": model_size,
        "transcriber_name": transcriber_name,
        "eval_seed": EVAL_SEED,
        "confirm_seeds": list(CONFIRM_SEEDS),
        "postproc": postproc,
        "version": EVAL_FINGERPRINT_VERSION,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_passage_fingerprint(
    reference_text: str,
    language: str,
    model_size: str,
    transcriber_name: str,
    passage_id: str,
    passage_text: str,
    postproc: bool = False,
) -> str:
    """sha256 hex of fp_main's inputs plus one validation passage's identity.

    Same canonical encoding and fp_main inputs as
    :func:`compute_eval_fingerprint` (including the v4 ``postproc`` axis —
    validation passages synthesize through the same DSP setting), plus the
    fixed passage id (``"clara"`` / ``"hard-stress"``) and the passage text —
    a distinct hex per passage, so a passage-text change invalidates only
    that passage's cached validation state. Same schema version pin.
    """
    payload = {
        "reference_text": reference_text,
        "language": language,
        "model_size": model_size,
        "transcriber_name": transcriber_name,
        "eval_seed": EVAL_SEED,
        "confirm_seeds": list(CONFIRM_SEEDS),
        "passage_id": passage_id,
        "passage_text": passage_text,
        "postproc": postproc,
        "version": EVAL_FINGERPRINT_VERSION,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """sha256 hex of the file's bytes (the ``source_sha256`` log header)."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _live(message: str) -> None:
    """Liveness line: stderr, flushed immediately (CPU stages are slow)."""
    print(message, file=sys.stderr, flush=True)


def _takes_kwarg(fn: Callable[..., object], name: str) -> bool:
    """Whether ``fn`` accepts keyword argument ``name`` (or swallows ``**kwargs``).

    Additive synthesize kwargs (``best_fast``, ``run_lines``) must not break
    older test stubs with fixed signatures — the same discipline as the
    pre-T6 ``chunk_stats`` sniff in :func:`_synthesize_sample`.
    """
    try:
        parameters = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


# The progress bar is created by run_eval in a later step; every call site
# falls back to _live lines when this helper returns None (tqdm missing or
# broken is never warn-and-skip — it only downgrades the console UX).
def _progress_bar(total: int) -> tqdm.tqdm | None:
    """A stderr tqdm bar for ``total`` passes, or ``None`` without tqdm.

    tqdm is imported lazily so a base install (no eval extra) imports this
    module cleanly; any import failure degrades to ``None``.
    """
    try:
        import tqdm
    except Exception:  # noqa: BLE001 — a broken tqdm install degrades to _live, never crashes
        return None
    return tqdm.tqdm(total=total, file=sys.stderr, disable=total <= 0, unit="pass")


# ---------------------------------------------------------------------------
# T7 run summaries (plan §5): pure builders + the two ``_live`` call sites in
# ``run_eval`` (pre: right after planning, BEFORE T6's bar creation; end:
# after the ranking-table print). stderr at ALL levels including 0 (the §3
# carve-out); stdout, logs, and sidecars are never touched by these.
# ---------------------------------------------------------------------------


def _pre_summary(plans: list[_Planned], high_validation: int, min_rating: int | None) -> list[str]:
    """The pre-run stderr summary: plan totals + per-level cached-vs-missing.

    Pure function of the plans (no I/O) — :func:`run_eval` prints each line
    via ``_live`` right after planning (plan §5), before T6's bar creation
    (the §7 composition order). Totals first (to-run / full-cached /
    partial-cached counts, plus the rating-skipped count ALWAYS when the
    gate is set — even at 0), then one ``validation L<i>:`` line per required
    passage when ``high_validation >= 1``. Per level, ``cached`` counts plans
    whose hydrated state already carries that passage (a full hit whose main
    warranted validation, or a partial's non-missing hydrated record) and
    ``to-run`` counts plans that will synthesize it (fresh mains — their
    validation trigger is decided per main verdict at run time, so the fresh
    count is an upper bound — plus partials missing the passage). A WARN/FAIL
    main's full hit counts in NEITHER bucket (validation never ran and never
    will); rating-skipped plans count in neither.
    """
    to_run = sum(
        1
        for planned in plans
        if not planned.rating_skipped and planned.cached is None and planned.partial_result is None
    )
    full_cached = sum(1 for planned in plans if planned.cached is not None)
    partial = sum(1 for planned in plans if planned.partial_result is not None)
    rating_skipped = sum(1 for planned in plans if planned.rating_skipped)
    counts = [f"{to_run} to-run", f"{full_cached} full-cached", f"{partial} partial-cached"]
    if min_rating is not None:
        counts.append(f"{rating_skipped} rating-skipped")
    lines = [f"eval plan: {len(plans)} samples: {', '.join(counts)}"]
    for level, (passage_id, _) in enumerate(VALIDATION_PASSAGES[:high_validation], start=1):
        cached = 0
        run = 0
        for planned in plans:
            if planned.rating_skipped:
                continue
            if planned.partial_result is not None:
                # A partial's main is PASS/REVIEW by construction: every
                # missing passage WILL synthesize, every hydrated one is
                # already cached.
                if passage_id in planned.partial_missing:
                    run += 1
                else:
                    cached += 1
            elif planned.cached is not None:
                if planned.cached.result.verdict in ("PASS", "REVIEW"):
                    cached += 1
            else:
                run += 1
        lines.append(f"validation L{level}: {passage_id} — {cached} cached, {run} to-run")
    return lines


def _end_summary(
    plans: list[_Planned], collected: list[SampleResult | None], min_rating: int | None
) -> list[str]:
    """The post-run stderr summary: fresh-only timing averages + totals.

    Pure function of the plans and the slot-aligned collected results (the
    timings ride on the results) — :func:`run_eval` prints each line via
    ``_live`` after the ranking-table print (plan §5). Averages cover FRESH
    work only: cached results are excluded by plan classification (their
    hydrated timings are zeroed in-memory anyway — the ``_cached_hit``
    precedent — so they could never pollute the averages); a partial's main
    pass is cached and NEVER counts toward the main averages, while its
    fresh (drained) passages contribute to their per-passage buckets — the
    hydrated records of a partial are excluded by ``partial_missing``, not
    by timing values. Per-passage lines render in level order, only for
    passages with at least one fresh timing; the main line needs at least
    one fresh main. The totals line always prints.
    """
    full_cached = sum(1 for planned in plans if planned.cached is not None)
    partial = sum(1 for planned in plans if planned.partial_result is not None)
    rating_skipped = sum(1 for planned in plans if planned.rating_skipped)
    processed = sum(
        1
        for planned in plans
        if not planned.rating_skipped and planned.cached is None and planned.partial_result is None
    )
    counts = [f"{processed} processed", f"{full_cached} cached", f"{partial} partial"]
    if min_rating is not None:
        counts.append(f"{rating_skipped} rating-skipped")
    lines = [f"eval summary: {len(plans)} samples: {', '.join(counts)}"]
    main_synth: list[float] = []
    main_transcribe: list[float] = []
    passage_synth: dict[str, list[float]] = {}
    passage_transcribe: dict[str, list[float]] = {}
    for planned, result in zip(plans, collected):
        if result is None or planned.rating_skipped or planned.cached is not None:
            continue  # rating-skipped slots and full hits never contribute
        if planned.partial_result is None:
            main_synth.append(result.synthesis_s)
            main_transcribe.append(result.transcribe_s)
            fresh_passages: set[str] | None = None
        else:
            # Partial sample: the hydrated main is cached (never averaged);
            # only the drained passages' records are fresh.
            fresh_passages = set(planned.partial_missing)
        for record in result.validation:
            if fresh_passages is not None and record.passage not in fresh_passages:
                continue  # a partial's hydrated record: cached, not averaged
            passage_synth.setdefault(record.passage, []).append(record.synthesis_s)
            passage_transcribe.setdefault(record.passage, []).append(record.transcribe_s)
    if main_synth:
        lines.append(
            f"main: avg synthesis {sum(main_synth) / len(main_synth):.3f}s, "
            f"avg transcribe {sum(main_transcribe) / len(main_transcribe):.3f}s"
            f" (n={len(main_synth)})"
        )
    for level, (passage_id, _) in enumerate(VALIDATION_PASSAGES, start=1):
        synth = passage_synth.get(passage_id)
        if not synth:
            continue
        transcribe = passage_transcribe.get(passage_id, [])
        lines.append(
            f"validation L{level}: {passage_id} — "
            f"avg synthesis {sum(synth) / len(synth):.3f}s, "
            f"avg transcribe {sum(transcribe) / len(transcribe):.3f}s (n={len(synth)})"
        )
    return lines


def _word_indices(units: list[str], words: list[str]) -> list[int | None]:
    """1-based positions of ``words`` inside ``units``.

    Scans with a moving cursor so repeated words map to successive
    occurrences, matching the alignment's left-to-right order (the .log
    convention: 1-based, per the plan example ``(ref word 31)``). A word
    that never matches yields None (annotation omitted) instead of raising.
    """
    out: list[int | None] = []
    cursor = 0
    for word in words:
        found = next((i for i in range(cursor, len(units)) if units[i] == word), None)
        out.append(None if found is None else found + 1)
        if found is not None:
            cursor = found + 1
    return out


def render_error_item(
    kind: str, entry: str | tuple[str, str], word_index: int | None = None
) -> str:
    """The one error-item renderer, shared by the terminal block and the .log.

    ``kind`` is one of "mispronounced" (entry is a ``(ref, hyp)`` pair,
    rendered ``"ref" -> "hyp"``), "missing" or "extra" (entry is the unit,
    rendered quoted). The 1-based ``(ref word N)`` / ``(hyp word N)``
    annotation is log-only: the terminal block omits it (plan console UX).
    """
    if kind == "mispronounced":
        ref, hyp = entry
        text, label = f'"{ref}" -> "{hyp}"', "ref"
    else:
        text, label = f'"{entry}"', "hyp"
    if kind == "missing" or word_index is None:
        return text
    return f"{text} ({label} word {word_index})"


def render_error_list(
    kind: str,
    entries: list | tuple,
    word_indices: list[int | None] | None = None,
    limit: int | None = None,
) -> list[str]:
    """Render one error list via :func:`render_error_item`, optionally truncating.

    ``limit`` is the terminal's truncation budget: beyond it the tail is
    replaced by ``... +N more (see log)``. The log passes ``limit=None`` and
    keeps every item. ``kind == "missing"`` never carries an index.
    """
    indices = word_indices if word_indices is not None else [None] * len(entries)
    items = [render_error_item(kind, entry, idx) for entry, idx in zip(entries, indices)]
    if limit is not None and len(items) > limit:
        items = items[:limit]
        items.append(f"... +{len(entries) - limit} more (see log)")
    return items


def _score_line(result: SampleResult) -> str:
    """The ``score:`` line (also the whole output of a quiet single-file run)."""
    s = result.score
    return (
        f"score: WER {_pct(s.wer)} (S{len(s.mispronounced)} D{len(s.missing)}"
        f" I{len(s.extra)})  CER {_pct(s.cer)}   verdict: {result.verdict}"
    )


def _sample_block(result: SampleResult) -> str:
    """The per-sample stdout block (plan Console UX, byte-exact)."""
    s = result.score
    lines = [*result.chunk_lines, f"=== {result.name} ===", _score_line(result)]
    if s.phrase_recall:
        rendered = "  ".join(
            f'"{phrase}" [{"HIT" if hit else "MISS"}]' for phrase, hit in s.phrase_recall.items()
        )
        lines.append(f"phrase: {rendered}")
    for kind, entries in (
        ("mispronounced", s.mispronounced),
        ("missing", s.missing),
        ("extra", s.extra),
    ):
        items = render_error_list(kind, entries, limit=_MAX_LIST_ITEMS)
        rendered = "  ".join(items)
        lines.append(f"{kind} ({len(entries)}):" + (f" {rendered}" if items else ""))
    dropped = list(s.dropped_sentences)
    shown = dropped[:_MAX_LIST_ITEMS]
    if len(dropped) > _MAX_LIST_ITEMS:
        shown.append(f"... +{len(dropped) - _MAX_LIST_ITEMS} more (see log)")
    lines.append(f"dropped ({len(dropped)}):" + (f" {'  '.join(shown)}" if shown else ""))
    if not dropped:
        # T5 sidecar-source rescue renders the reduced ``confirm: cached``
        # line (no confirm detail survives in a sidecar); everything else
        # keeps the fresh-run rendering byte-identically.
        lines.append("confirm: cached" if result.confirm_cached else "confirm: not-run")
    elif result.confirm_seeds:
        rendered = ", ".join(
            f"seed {seed} {outcome}"
            for seed, outcome in zip(result.confirm_seeds, result.confirm_results)
        )
        lines.append(f"confirm: {rendered} -> {result.verdict}")
    else:
        # Confirm was attempted but every seed failed infra-wise (see notes).
        lines.append(f"confirm: unavailable -> {result.verdict}")
    missed = [keyword for keyword, hit in s.keyword_recall.items() if not hit]
    if missed:
        lines.append(f"keywords-missing ({len(missed)}): {'  '.join(missed)}")
    warn_parts = []
    if result.warnings_no_eos:
        warn_parts.append(f"no_eos {result.warnings_no_eos}")
    if result.warnings_skipped_words:
        warn_parts.append(f"skipped_words {result.warnings_skipped_words}")
    if warn_parts:
        lines.append(f"warnings: {', '.join(warn_parts)}")
    lines.append(f"log: {result.log}")
    # Validation lines (plan todo 8): appended AFTER every existing line, so
    # the level-0 block is byte-identical to the pre-validation render.
    # ``L<i>`` is the record's position in level order (L1 = clara, L2 =
    # hard-stress); WER/CER come from the record's score (rounded percents —
    # identical raw or re-parsed) and the verdict is the record's verdict
    # (the log's parsed value on a resumed run, via ``verdict_override``).
    if result.validation:
        for level, record in enumerate(result.validation, start=1):
            rs = record.score
            lines.append(
                f"validation L{level}: {record.passage} WER {_pct(rs.wer)}"
                f" CER {_pct(rs.cer)} {record.verdict}"
            )
        lines.append(f"overall verdict: {result.final_verdict}")
    return "\n".join(lines)


@dataclass
class _ParsedRow:
    """Ranking-table row re-parsed from a skipped sample's log headers.

    Feeds :func:`_ranking_table` ONLY — never the stdout block (that is
    re-rendered from the full-body parse through :func:`_sample_block`).
    ``wer``/``cer`` are 1-decimal percents parsed from the log's
    ``overall_wer:``/``overall_cer:`` headers (plan todo 8: the ranking
    values are the worst-wins numbers); a log without them — every level-0
    log — falls back to the main ``wer:``/``cer:`` headers, and ``verdict``
    likewise prefers ``overall_verdict:`` over the main ``verdict:``.
    ``main_wer``/``main_cer`` are the log's main ``wer:``/``cer:`` percents
    (parsed fractions): the worst-marker comparison source. ``missed`` is
    the ``wer:`` line's ``D`` field (deletions; NOT dropped sentences) and
    ``dropped`` the ``dropped_sentences:`` bullet count — main-pass counts
    either way. Accepted deviation (plan T2/T8): resumed rows sort on these
    rounded percents while fresh rows sort on raw fractions, so near-tie
    order can differ from a fresh run.
    """

    name: str
    wer: float
    cer: float
    missed: int
    dropped: int
    verdict: str
    main_wer: float
    main_cer: float


def _row_fields(result: SampleResult | _ParsedRow) -> tuple[str, float, float, int, int, str, bool]:
    """(name, wer, cer, missed, dropped, verdict, worst_marked) per row.

    Fresh rows rank on the worst-wins values (:attr:`SampleResult.
    ranking_wer_cer` — max WER/CER across the main pass + validation
    records — and :attr:`final_verdict`); parsed rows carry the log's
    overall values with main fallback. ``worst_marked`` is True when the
    row's worst-wins WER/CER differ from its main-pass values (some
    validation passage scored worse) — :func:`_ranking_table` renders it as
    the ``*`` worst marker on the WER cell; the marker never affects
    ordering. The table keeps its fixed 7-column format and the ``rank
    sample WER CER missed dropped verdict`` header stable: the WER/CER
    columns show the worst values and the verdict column the final tier —
    no per-passage columns (per-passage detail lives in the stdout block
    and the ``.log``'s ``validation:`` sections). Level 0: overall == main,
    so the table renders byte-identically to the pre-validation layout.
    """
    if isinstance(result, _ParsedRow):
        marked = result.wer != result.main_wer or result.cer != result.main_cer
        return (
            result.name,
            result.wer,
            result.cer,
            result.missed,
            result.dropped,
            result.verdict,
            marked,
        )
    wer, cer = result.ranking_wer_cer
    s = result.score
    marked = wer != s.wer or cer != s.cer
    return (
        result.name,
        wer,
        cer,
        len(s.missing),
        len(s.dropped_sentences),
        result.final_verdict,
        marked,
    )


def _ranking_table(results: Sequence[SampleResult | _ParsedRow]) -> str:
    """Fixed-width ranking table, worst-WER asc (CER tiebreak, then name).

    A ``*`` appended to a row's WER cell marks a row whose worst-wins
    values differ from its main-pass values (a validation passage scored
    worse than the main pass); unmarked rows have overall == main (every
    level-0 row renders unmarked, byte-identical to the pre-validation
    layout). Display-only: the sort key stays (worst_wer, worst_cer, name).
    Resumed rows compare parsed percents, so the same near-tie rounding
    deviation as the sort applies to the marker.
    """
    ranked = sorted((_row_fields(result) for result in results), key=lambda f: (f[1], f[2], f[0]))
    headers = ("rank", "sample", "WER", "CER", "missed", "dropped", "verdict")
    rows = [
        (
            str(rank),
            name,
            _pct(wer) + ("*" if mark else ""),
            _pct(cer),
            str(missed),
            str(dropped),
            verdict,
        )
        for rank, (name, wer, cer, missed, dropped, verdict, mark) in enumerate(ranked, start=1)
    ]
    # max([literal]) not max(x, *gen): with zero rows, max(single int) raises.
    widths = tuple(
        max([len(header), *(len(row[column]) for row in rows)])
        for column, header in enumerate(headers)
    )
    # Minimum widths pin the plan's example table (the percent columns hold
    # the full-scale "100.0%"; the other minimums are their header sizes).
    mins = (4, 6, 6, 6, 6, 7, 7)
    widths = tuple(max(width, min_width) for width, min_width in zip(widths, mins))
    lines = ["  ".join(header.ljust(width) for header, width in zip(headers, widths))]
    lines.append("  ".join("-" * width for width in widths))
    for row in rows:
        lines.append("  ".join(cell.ljust(width) for cell, width in zip(row, widths)))
    return "\n".join(line.rstrip() for line in lines)


def _log_items(kind: str, entries: list | tuple, word_indices: list[int | None] | None = None):
    """One .log error section's bullet lines (full lists, ``<none>`` when empty)."""
    items = render_error_list(kind, entries, word_indices=word_indices)
    return [f"  - {item}" for item in items] if items else ["  - <none>"]


def _attribute_dropped(result: SampleResult, chunk_stats: list) -> list[str]:
    """Attribute each dropped sentence to the synthesis run(s) that spoke it.

    Occurrence-wise greedy: sentences tile the reference in order, so each
    single-run match advances that run's cursor and repeated sentences map
    to successive occurrences. A sentence split across a run boundary names
    both runs' positions; anything else is ``(unmapped)`` (e.g. scrubbed
    run texts). Returns the parenthesized annotations, one per sentence.
    """
    audio = [entry for entry in chunk_stats if entry["kind"] == "audio"]
    run_words = [process_text(entry["text"]).split() for entry in audio]
    cursors = [0] * len(audio)
    annotations: list[str] = []
    for sentence in result.score.dropped_sentences:
        words = process_text(sentence).split()
        match: tuple[int, int] | None = None
        for run, total in enumerate(run_words):
            for offset in range(cursors[run], len(total) - len(words) + 1):
                if total[offset : offset + len(words)] == words:
                    match = (run, offset)
                    cursors[run] = offset + len(words)
                    break
            if match is not None:
                break
        if match is not None:
            run, offset = match
            pos = ["head", "mid", "tail"][int(offset / len(run_words[run]) * 3)]
            entry = audio[run]
            annotations.append(
                f"(run {entry['index']}, {pos}, {entry['seconds']:.1f}s, rms {entry['rms']:.2f})"
            )
            continue
        split: tuple[int, int] | None = None
        for run in range(len(audio) - 1):
            head_words, tail_words = run_words[run], run_words[run + 1]
            for k in range(1, min(len(words) - 1, len(head_words)) + 1):
                if head_words[-k:] + tail_words[: len(words) - k] == words:
                    split = (run, k)
                    break
            if split is not None:
                break
        if split is not None:
            run, k = split
            pos_a = ["head", "mid", "tail"][
                int((len(run_words[run]) - k) / len(run_words[run]) * 3)
            ]
            pos_b = "head"  # the run r+1 part always starts at offset 0
            annotations.append(
                f"(runs {audio[run]['index']}({pos_a})+{audio[run + 1]['index']}({pos_b}))"
            )
            continue
        annotations.append("(unmapped)")
    return annotations


def _audio_health(wav_path: Path) -> list[str]:
    """Advisory audio-health bullets, read straight from the kept WAV.

    Pure-stdlib forensics (``wave`` + raw int16 samples): duration, silence
    share, clipping share, peak and RMS. A missing or empty WAV renders the
    advisory shape instead of stats (the silence note already says why).
    """
    nframes = 0
    samples = array.array("h")
    try:
        with wave.open(str(wav_path), "rb") as stream:
            nframes = stream.getnframes()
            samples.frombytes(stream.readframes(nframes))
    except (OSError, wave.Error, EOFError, ValueError):
        nframes = 0
        samples = array.array("h")
    n = len(samples)
    if nframes == 0 or n == 0:
        return [
            "  - audio_s: 0.0",
            "  - advisory: synthesis produced no usable audio (no audio stats)",
        ]
    magnitudes = [abs(sample) for sample in samples]
    silence_frac = sum(magnitude < 256 for magnitude in magnitudes) / n
    clip_frac = sum(magnitude >= 32000 for magnitude in magnitudes) / n
    peak = max(magnitudes) / 32767
    rms = math.sqrt(sum(sample * sample for sample in samples) / n) / 32767
    return [
        f"  - audio_s: {nframes / 24000:.3f}",
        f"  - silence_frac: {silence_frac:.3f}",
        f"  - clip_frac: {clip_frac:.3f}",
        f"  - peak: {peak:.3f}",
        f"  - rms: {rms:.3f}",
    ]


def _write_log(
    result: SampleResult,
    reference_text: str,
    chunk_stats: list | None = None,
    *,
    source_sha256: str = "",
    high_validation: int = 0,
    postproc: bool = False,
) -> None:
    """Write the per-sample .log (UTF-8/LF; keys + order byte-exact per plan).

    Idempotent full rewrite: the confirm flow calls it again after the
    seed-confirm pass so the verdict/confirm sections reflect the final
    state. ``chunk_stats`` feeds the ``chunks:`` section and the dropped
    sentence attribution (None renders ``<none>``/unmapped).
    ``source_sha256`` is the precomputed hash of the input sample's bytes
    (callers compute it via :func:`sha256_file`); the fingerprint is a pure
    function of the fingerprinted inputs, so both headers are identical on
    the confirm re-write. ``high_validation`` no longer enters the
    fingerprint (v3, plan T2): the logged fp_main is level-independent.
    ``postproc`` is the v4 fingerprint axis (the ``--best-fast`` DSP chain).
    """
    s = result.score
    stats = [] if chunk_stats is None else chunk_stats
    ref_processed = process_text(reference_text)
    hyp_processed = process_text(result.transcript)
    if is_cer_language(result.language):
        ref_units, hyp_units = list(ref_processed), list(hyp_processed)
    else:
        ref_units, hyp_units = ref_processed.split(), hyp_processed.split()
    mis_indices = _word_indices(ref_units, [ref for ref, _ in s.mispronounced])
    extra_indices = _word_indices(hyp_units, s.extra)
    fingerprint = compute_eval_fingerprint(
        reference_text,
        result.language,
        result.model_size,
        result.transcriber_name,
        postproc=postproc,
    )
    lines = [
        f"sample: {result.name}",
        f"reference: {reference_text}",
        f"language: {result.language}",
        f"seed: {result.seed}",
        f"fingerprint: {fingerprint}",
        f"source_sha256: {source_sha256}",
        f"audio: {result.wav}",
        (
            f"wer: {_pct(s.wer)} (S{len(s.mispronounced)} D{len(s.missing)}"
            f" I{len(s.extra)} of N{len(ref_units)})"
        ),
        f"cer: {_pct(s.cer)}",
        f"verdict: {result.verdict}",
        f"synthesis_s: {result.synthesis_s:.1f}",
        f"transcribe_s: {result.transcribe_s:.1f}",
        f"warnings_no_eos: {result.warnings_no_eos}",
        f"warnings_skipped_words: {result.warnings_skipped_words}",
        f"transcript: {result.transcript}",
    ]
    lines.append("mispronounced:")
    lines.extend(_log_items("mispronounced", s.mispronounced, mis_indices))
    lines.append("missing:")
    lines.extend(_log_items("missing", s.missing))
    lines.append("extra:")
    lines.extend(_log_items("extra", s.extra, extra_indices))
    lines.append("phrase_recall:")
    if s.phrase_recall:
        lines.extend(
            f'  - "{phrase}": {"HIT" if hit else "MISS"}' for phrase, hit in s.phrase_recall.items()
        )
    else:
        lines.append("  - <none>")
    lines.append("keyword_recall:")
    if s.keyword_recall:
        lines.extend(
            f'  - "{keyword}": {"HIT" if hit else "MISS"}'
            for keyword, hit in s.keyword_recall.items()
        )
    else:
        lines.append("  - <none>")
    lines.append("dropped_sentences:")
    if s.dropped_sentences:
        lines.extend(
            f'  - "{sentence}" {annotation}'
            for sentence, annotation in zip(s.dropped_sentences, _attribute_dropped(result, stats))
        )
    else:
        lines.append("  - <none>")
    lines.append("stutter:")
    lines.append(f"  - {'  '.join(s.stutter)}" if s.stutter else "  - <none>")
    lines.append("chunks:")
    if stats:
        lines.extend(
            f"  - run {entry['index']}: {entry['kind']}, {len(entry['text'])} chars,"
            f" {entry['seconds']:.1f}s, rms {entry['rms']:.2f}"
            for entry in stats
        )
    else:
        lines.append("  - <none>")
    lines.append("audio_health:")
    lines.extend(_audio_health(result.wav))
    lines.append("confirm:")
    if result.confirm_seeds:
        lines.extend(
            f"  - seed {seed}: {outcome}"
            for seed, outcome in zip(result.confirm_seeds, result.confirm_results)
        )
    else:
        lines.append("  - <none>")
    # Empty value keeps the grep-stable key bare (no trailing space).
    lines.append(f"notes: {result.notes}".rstrip())
    # Validation sections (plan todo 8) — APPEND-only after every existing
    # key, never interleaved: the main-passage portion above is byte-stable
    # (the pre-validation main/confirm writes render an identical prefix),
    # and level-0 runs (empty records) append nothing at all. Format
    # contract — writer here, parser in :func:`parse_log_body`; keep both
    # in sync:
    #   validation:
    #     - passage: <id>               # fixed ("clara", "hard-stress") ids
    #       fingerprint: <hex>          # per-passage fp (v3, plan T2)
    #       reference: <full passage text — the ``reference:`` convention>
    #       wer: <pct> (S<s> D<d> I<i> of N<n>)
    #       cer: <pct>
    #       verdict: <tier>
    #       transcript: <full ASR text>
    #       dropped: <count of dropped sentences>
    #       confirm:
    #         - seed <n>: clean|dropped     (or "      - <none>")
    #       notes: <notes, bare key when empty>
    #   ...one bullet per required passage, in level order, then:
    #   overall_wer: <pct>             # max WER across main + extras
    #   overall_cer: <pct>             # max CER across main + extras
    #   overall_verdict: <tier>        # worst tier FAIL > WARN > REVIEW > PASS
    # All three overall lines are read off the todo-7 result-model
    # properties (:attr:`overall_wer`/`overall_cer`/`final_verdict`) — never
    # recomputed here.
    if result.validation:
        lines.append("validation:")
        for record in result.validation:
            rs = record.score
            ref_processed = process_text(record.reference_text)
            if is_cer_language(result.language):
                ref_count = len(ref_processed)
            else:
                ref_count = len(ref_processed.split())
            passage_fp = compute_passage_fingerprint(
                reference_text,
                result.language,
                result.model_size,
                result.transcriber_name,
                record.passage,
                record.reference_text,
                postproc=postproc,
            )
            lines.append(f"  - passage: {record.passage}")
            lines.append(f"    fingerprint: {passage_fp}")
            lines.append(f"    reference: {record.reference_text}")
            lines.append(
                f"    wer: {_pct(rs.wer)} (S{len(rs.mispronounced)} D{len(rs.missing)}"
                f" I{len(rs.extra)} of N{ref_count})"
            )
            lines.append(f"    cer: {_pct(rs.cer)}")
            lines.append(f"    verdict: {record.verdict}")
            lines.append(f"    transcript: {record.transcript}")
            lines.append(f"    dropped: {len(rs.dropped_sentences)}")
            lines.append("    confirm:")
            if record.confirm_seeds:
                lines.extend(
                    f"      - seed {seed}: {outcome}"
                    for seed, outcome in zip(record.confirm_seeds, record.confirm_results)
                )
            else:
                lines.append("      - <none>")
            # Empty value keeps the grep-stable key bare (no trailing space).
            lines.append(f"    notes: {record.notes}".rstrip())
        lines.append(f"overall_wer: {_pct(result.overall_wer)}")
        lines.append(f"overall_cer: {_pct(result.overall_cer)}")
        lines.append(f"overall_verdict: {result.final_verdict}")
    with open(result.log, "w", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")


def _read_log_lines(log: Path) -> list[str] | None:
    """The log's lines, or None when the file is missing/unreadable/binary."""
    try:
        return log.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None


def parse_log_headers(log: Path, expected_name: str) -> dict | None:
    """Parse the stable ``key: value`` headers for the resume skip-check.

    Returns ``{fingerprint, source_sha256, wer, cer, verdict, missed_D,
    dropped_bullets, overall_wer, overall_cer, overall_verdict}`` —
    ``missed_D`` is the ``wer:`` line's ``D`` field (deletions; NOT dropped
    sentences) and ``dropped_bullets`` counts the ``dropped_sentences:``
    bullets (``  - <none>`` = 0; there is no ``dropped:`` header). The
    ``overall_*`` keys (plan todo 8) carry the log's worst-wins values when
    the ``overall_wer:``/``overall_cer:``/``overall_verdict:`` headers are
    present and fall back to the main values when absent, so level-0 and
    pre-todo-8 logs never fail the hit. ``None`` on a missing file, a
    missing-or-unparseable required header, a ``sample:`` mismatch, a
    present-but-malformed ``overall_*:`` value, or an off-tier ``verdict:``
    value (corrupt log) — old-format
    logs without the new headers yield ``None``, never a false hit.
    """
    lines = _read_log_lines(log)
    if lines is None:
        return None
    headers: dict[str, str] = {}
    for line in lines:
        if not line or line.startswith(" "):
            continue
        key, sep, value = line.partition(": ")
        if sep:
            headers[key] = value
    if headers.get("sample") != expected_name:
        return None
    required = ("fingerprint", "source_sha256", "wer", "cer", "verdict")
    if any(key not in headers for key in required):
        return None
    wer_match = re.fullmatch(r"(\d+(?:\.\d+)?)% \(S\d+ D(\d+) I\d+ of N\d+\)", headers["wer"])
    cer_match = re.fullmatch(r"(\d+(?:\.\d+)?)%", headers["cer"])
    if wer_match is None or cer_match is None:
        return None
    if headers["verdict"] not in _VERDICT_TIERS:
        return None
    # Overall (worst-wins) headers — plan todo 8. Optional: absent on every
    # level-0 log, where overall == main. Present-but-malformed is a corrupt
    # log (None -> re-process), never a crash.
    overall_wer_match = None
    overall_cer_match = None
    overall_wer_raw = headers.get("overall_wer")
    overall_cer_raw = headers.get("overall_cer")
    overall_verdict = headers.get("overall_verdict")
    if overall_wer_raw is not None:
        overall_wer_match = re.fullmatch(r"(\d+(?:\.\d+)?)%", overall_wer_raw)
        if overall_wer_match is None:
            return None
    if overall_cer_raw is not None:
        overall_cer_match = re.fullmatch(r"(\d+(?:\.\d+)?)%", overall_cer_raw)
        if overall_cer_match is None:
            return None
    if overall_verdict is not None and overall_verdict not in _VERDICT_TIERS:
        return None
    dropped_bullets = 0
    in_dropped = False
    for line in lines:
        if line == "dropped_sentences:":
            in_dropped = True
        elif in_dropped:
            if line.startswith("  - "):
                if line != "  - <none>":
                    dropped_bullets += 1
            else:
                in_dropped = False
    wer = float(wer_match.group(1)) / 100.0
    cer = float(cer_match.group(1)) / 100.0
    return {
        "fingerprint": headers["fingerprint"],
        "source_sha256": headers["source_sha256"],
        "wer": wer,
        "cer": cer,
        "verdict": headers["verdict"],
        "missed_D": int(wer_match.group(2)),
        "dropped_bullets": dropped_bullets,
        "overall_wer": float(overall_wer_match.group(1)) / 100.0 if overall_wer_match else wer,
        "overall_cer": float(overall_cer_match.group(1)) / 100.0 if overall_cer_match else cer,
        "overall_verdict": overall_verdict if overall_verdict is not None else headers["verdict"],
    }


def _strip_word_annotation(item: str) -> str:
    """``'"word" (ref word 3)'`` -> ``'"word"'`` (log-only annotation off)."""
    match = re.fullmatch(r'"(.*)" \((?:ref|hyp) word \d+\)', item)
    return match.group(1) if match else item


def _parse_validation_body(lines: list[str], passages: tuple[str, ...]) -> list[dict] | None:
    """The ``validation:`` section bodies as hydration dicts (plan todo 8).

    Full-parser counterpart of the writer's format contract (see the
    ``validation:`` block in :func:`_write_log`): one ``  - passage: <id>``
    bullet per passage with ``    ``-key continuations and ``      - ``
    confirm bullets. Tolerant by contract: an absent section yields ``[]``;
    ANY malformed line — an identity mismatch against ``passages`` (the
    fixed ``("clara", "hard-stress")`` ids), a duplicated passage, an
    unparseable percent/count/tier, or an unknown key shape — yields
    ``None``, a miss that re-processes the sample, never a raise. Returns
    one dict per passage in log order: ``{passage, reference_text, wer,
    counts, cer, verdict, transcript, dropped, confirm, notes,
    fingerprint}`` where ``counts`` is the wer line's ``(S, D, I, N)``,
    ``confirm`` a list of ``(seed, outcome)``, and ``fingerprint`` the
    section's per-passage fp bullet (``""`` when absent — v2-era logs;
    staleness is the decider's call, plan T3).
    """
    records: list[dict] = []
    current: dict | None = None
    in_group = False
    for line in lines:
        if line == "validation:":
            if in_group:
                return None  # a second validation: header — corrupt write
            in_group = True
            current = None
        elif in_group:
            if line.startswith("  - "):
                if current is not None:
                    records.append(current)  # consecutive bullets: close the last
                bullet = line[4:]
                match = re.fullmatch(r"passage: (\S+)", bullet)
                if match is None or match.group(1) not in passages:
                    return None
                if any(record["passage"] == match.group(1) for record in records):
                    return None
                current = {"passage": match.group(1), "confirm": [], "notes": ""}
            elif line.startswith("      - "):
                if current is None:
                    return None  # confirm bullet before any section bullet
                item = line[8:]
                if item == "<none>":
                    continue  # confirm with no seeds
                match = re.fullmatch(r"seed (\d+): (clean|dropped)", item)
                if match is None:
                    return None
                current["confirm"].append((int(match.group(1)), match.group(2)))
            elif line.startswith("    "):
                if current is None:
                    continue  # continuation line before any section bullet
                body_line = line[4:]
                if body_line == "confirm:":
                    continue  # the confirm header itself; bullets follow
                valued = re.fullmatch(r"([a-z]+): (.*)", body_line)
                bare = re.fullmatch(r"([a-z]+):", body_line)
                if valued is not None:
                    current[valued.group(1)] = valued.group(2)
                elif bare is not None:
                    current[bare.group(1)] = ""
                else:
                    return None
            elif not line.startswith("  "):
                # Group terminator (e.g. the overall_*: headers) — close the
                # open section; nothing validation-shaped follows it.
                if current is not None:
                    records.append(current)
                    current = None
                in_group = False
    if current is not None:
        return None  # unterminated section (truncated write) — corrupt
    parsed_records: list[dict] = []
    for record in records:
        for key in ("reference", "wer", "cer", "verdict", "transcript", "dropped"):
            if key not in record:
                return None
        match = re.fullmatch(r"(\d+(?:\.\d+)?)% \(S(\d+) D(\d+) I(\d+) of N(\d+)\)", record["wer"])
        cer_match = re.fullmatch(r"(\d+(?:\.\d+)?)%", record["cer"])
        dropped_match = re.fullmatch(r"(\d+)", record["dropped"])
        if match is None or cer_match is None or dropped_match is None:
            return None
        if record["verdict"] not in _VERDICT_TIERS:
            return None
        parsed_records.append(
            {
                "passage": record["passage"],
                "reference_text": record["reference"],
                "wer": float(match.group(1)) / 100.0,
                "counts": (
                    int(match.group(2)),
                    int(match.group(3)),
                    int(match.group(4)),
                    int(match.group(5)),
                ),
                "cer": float(cer_match.group(1)) / 100.0,
                "verdict": record["verdict"],
                "transcript": record["transcript"],
                "dropped": int(dropped_match.group(1)),
                "confirm": record["confirm"],
                "notes": record["notes"],
                "fingerprint": record.get("fingerprint", ""),
            }
        )
    return parsed_records


def parse_log_body(log: Path) -> dict | None:
    """Parse the full block sections for skipped-sample stdout re-rendering.

    Returns the mispronounced/missing/extra item lists (word annotations
    stripped), ``phrase_recall``/``keyword_recall`` HIT/MISS dicts,
    ``dropped_sentences`` texts, ``confirm`` bullets, the warning counts,
    ``transcript`` and ``notes`` — everything :func:`_sample_block` needs —
    plus ``validation``: the ``validation:`` section bodies from
    :func:`_parse_validation_body` (empty list when the log carries none,
    which is every level-0 log; ``None`` on any malformed section). The
    writer emits the ``overall_wer:``/``overall_cer:``/``overall_verdict:``
    headers if and only if sections exist, so sections without them are a
    truncated write — a miss, never a wrong render.
    ``None`` when the file is missing, the ``sample:`` header is absent, or
    a warnings header's value is empty/non-numeric (a truncated or
    hand-edited log — unusable for re-rendering, so the sample re-processes
    instead of raising or rendering wrong counts).
    """
    lines = _read_log_lines(log)
    if lines is None:
        return None
    headers: dict[str, str] = {}
    for line in lines:
        if not line or line.startswith(" "):
            continue
        key, sep, value = line.partition(": ")
        if sep:
            headers[key] = value
    if "sample" not in headers:
        return None

    def bullets(section: str) -> list[str]:
        out: list[str] = []
        in_section = False
        for line in lines:
            if line == f"{section}:":
                in_section = True
            elif in_section:
                if line.startswith("  - "):
                    out.append(line[4:])
                else:
                    in_section = False
        return out

    def hit_miss(section: str) -> dict[str, bool]:
        out: dict[str, bool] = {}
        for item in bullets(section):
            key, sep, value = item.rpartition('": ')
            if sep:
                out[key.removeprefix('"')] = value == "HIT"
        return out

    def quoted(section: str) -> list[str]:
        out = []
        for item in bullets(section):
            if item == "<none>":
                continue
            stripped = _strip_word_annotation(item)
            match = re.fullmatch(r'"(.*)"', stripped)
            out.append(match.group(1) if match else stripped)
        return out

    def dropped_texts(section: str) -> list[str]:
        """``'"sentence" (run 4, tail, 1.1s, rms 0.02)'`` -> the sentence text."""
        out = []
        for item in bullets(section):
            if item == "<none>":
                continue
            match = re.fullmatch(r'"(.*)" (\(.*\))', item)
            out.append(match.group(1) if match else item)
        return out

    mispronounced: list[tuple[str, str]] = []
    for item in bullets("mispronounced"):
        match = re.fullmatch(r'"(.*)" -> "(.*)" (?:\(ref word \d+\))?', item)
        if match:
            mispronounced.append((match.group(1), match.group(2)))
    dropped = dropped_texts("dropped_sentences")
    confirm: list[tuple[int, str]] = []
    for item in bullets("confirm"):
        match = re.fullmatch(r"seed (\d+): (clean|dropped)", item)
        if match:
            confirm.append((int(match.group(1)), match.group(2)))
    try:
        warnings_no_eos = int(headers.get("warnings_no_eos", "0"))
        warnings_skipped_words = int(headers.get("warnings_skipped_words", "0"))
    except ValueError:
        return None
    validation = _parse_validation_body(lines, tuple(pid for pid, _ in VALIDATION_PASSAGES))
    if validation is None:
        return None
    if validation and any(
        headers.get(key) is None for key in ("overall_wer", "overall_cer", "overall_verdict")
    ):
        return None
    return {
        "mispronounced": mispronounced,
        "missing": quoted("missing"),
        "extra": quoted("extra"),
        "phrase_recall": hit_miss("phrase_recall"),
        "keyword_recall": hit_miss("keyword_recall"),
        "dropped_sentences": dropped,
        "confirm": confirm,
        "warnings_no_eos": warnings_no_eos,
        "warnings_skipped_words": warnings_skipped_words,
        "transcript": headers.get("transcript", ""),
        "notes": headers.get("notes", ""),
        "validation": validation,
    }


def validation_resume_hit(
    log: Path,
    validation_level: int,
    required_passages: tuple[str, ...],
    reference_text: str,
    language: str,
    model_size: str,
    transcriber_name: str,
    postproc: bool = False,
) -> list[str]:
    """Per-passage validation resume decider — returns the MISSING passages.

    Producer: the writer emits one ``validation:`` section per passage into
    the ``.log``, each carrying its per-passage ``fingerprint:`` bullet
    (v3, plan T2). Consumer: the planning loop consults this decider per
    sample to classify a main-pass hit as a full resume (empty return) or a
    partial one (the returned ids are the passages still to synthesize,
    plan T3). A main-pass hit must NOT imply a validation-pass hit: level 0
    requires nothing (``[]`` — main-only resume unchanged), level 1
    requires a fresh clara section, level 2 adds hard-stress. A passage is
    PRESENT only when its section exists AND its parsed ``fingerprint``
    bullet equals :func:`compute_passage_fingerprint` for the current
    inputs — an absent/empty bullet (v2-era or hand-written log) and a
    stale hex alike mark that passage missing. Tolerant by contract: a
    missing/unreadable log or any malformed section marks every required
    passage missing — a miss that re-processes, never a crash.
    """
    required = list(required_passages[:validation_level])
    if not required:
        return []
    lines = _read_log_lines(log)
    if lines is None:
        return required
    parsed = _parse_validation_body(lines, tuple(pid for pid, _ in VALIDATION_PASSAGES))
    if parsed is None:
        return required
    passage_texts = dict(VALIDATION_PASSAGES)
    by_id = {record["passage"]: record for record in parsed}
    missing: list[str] = []
    for passage_id in required:
        record = by_id.get(passage_id)
        passage_text = passage_texts.get(passage_id)
        if record is None or passage_text is None:
            missing.append(passage_id)
            continue
        current_fp = compute_passage_fingerprint(
            reference_text,
            language,
            model_size,
            transcriber_name,
            passage_id,
            passage_text,
            postproc=postproc,
        )
        if record["fingerprint"] != current_fp:
            missing.append(passage_id)
    return missing


def _plan_paths(
    sample: Path,
    outdir: Path,
    audio_dir: Path,
    root: Path | None = None,
    keep_wav: Path | None = None,
) -> tuple[str, Path, Path]:
    """Pure path math for one sample: display name, WAV path, .log path.

    ``root`` mirrors the sample's path relative to the collected folder so
    same-named files in different subdirectories never collide (None keeps
    the flat single-file layout). ``keep_wav`` overrides the kept WAV path
    (plan T4: yaml-bearing samples keep ``<stem>-pocket_tts.wav`` next to
    the input instead of ``eval_out/audio/``; None = the current layout,
    byte-identical to pre-T4 behavior). Parent dirs are created.
    """
    sample = Path(sample)
    if root is not None:
        try:
            key = sample.relative_to(root)
        except ValueError:
            key = Path(sample.name)
    else:
        key = Path(sample.name)
    name = key.as_posix()
    wav = audio_dir / key.with_suffix(".wav") if keep_wav is None else Path(keep_wav)
    log = outdir / key.with_suffix(".log")
    wav.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    return name, wav, log


@dataclass
class _SynthesizedSample:
    """A sample through synthesis, awaiting transcription."""

    sample: Path
    name: str
    wav: Path
    synthesis_s: float
    warn_counts: dict
    source_sha256: str = ""
    chunk_stats: list = field(default_factory=list)
    run_lines: list[str] = field(default_factory=list)


def _synthesize_sample(
    sample: Path,
    name: str,
    wav: Path,
    reference_text: str,
    language: str,
    synthesize_for_sample: Callable[..., Path],
    *,
    source_sha256: str,
    chunk_stats: list | None = None,
    progress: ProgressFn = None,
    passage_label: str = "main",
    best_fast: bool = False,
    collect_run_lines: bool = False,
) -> _SynthesizedSample:
    """Synthesize one planned sample (the pipeline's producer stage).

    ``source_sha256`` is the input's precomputed hash (run_eval hashes each
    sample once for the skip decision; re-hashing here would double the I/O).
    ``progress`` (plan T6) fires once after synthesis completes, with
    ``passage_label`` (``"main"`` or a validation passage id) — the bar's
    per-unit update hook; ``None`` keeps the pre-T6 behavior. ``best_fast``
    applies the ``--best-fast`` DSP chain inside the synthesis call (main,
    validation, and confirm lanes all share this helper or the same kwargs,
    so every re-synthesis of a sample uses one audio condition).
    ``collect_run_lines`` fills the returned ``run_lines`` with the
    ``--print-chunks`` display lines (the caller sets it for the main
    passage only — validation and confirm re-syntheses stay silent).
    """
    _live(f"synthesizing {name} ...")
    started = time.perf_counter()
    warn_counts: dict = {}
    stats: list = [] if chunk_stats is None else chunk_stats
    kwargs: dict = {}
    # Pre-T6 test stubs predate the additive chunk_stats keyword; the
    # signature sniff keeps them working (T6 updates the stubs).
    if chunk_stats is not None and (
        "chunk_stats" in inspect.signature(synthesize_for_sample).parameters
    ):
        kwargs["chunk_stats"] = stats
    lines: list[str] = []
    if collect_run_lines and _takes_kwarg(synthesize_for_sample, "run_lines"):
        kwargs["run_lines"] = lines
    if best_fast and _takes_kwarg(synthesize_for_sample, "best_fast"):
        kwargs["best_fast"] = True
    wav = synthesize_for_sample(
        sample,
        reference_text,
        language,
        seed=EVAL_SEED,
        out_wav=wav,
        warnings=warn_counts,
        **kwargs,
    )
    if progress is not None:
        progress(f"L0 {passage_label}")
    return _SynthesizedSample(
        sample=Path(sample),
        name=name,
        wav=Path(wav),
        synthesis_s=time.perf_counter() - started,
        warn_counts=warn_counts,
        source_sha256=source_sha256,
        chunk_stats=stats,
        run_lines=lines,
    )


def _score_transcript(reference_text: str, text: str, language: str) -> Score:
    """The one scoring path, shared by the sample pass and confirm re-scores."""
    return score(reference_text, text, language)


def _finish_sample(
    synth: _SynthesizedSample,
    reference_text: str,
    language: str,
    log: Path,
    transcriber: Transcriber,
    *,
    model_size: str = "small",
    transcriber_name: str = "faster-whisper",
    high_validation: int = 0,
    postproc: bool = False,
) -> SampleResult:
    """Transcribe + score + log one synthesized sample (the consumer stage)."""
    _live(f"transcribing {synth.name} ...")
    started = time.perf_counter()
    transcript = transcriber.transcribe(synth.wav, language)
    transcribe_s = time.perf_counter() - started
    result = SampleResult(
        sample=synth.sample,
        name=synth.name,
        log=log,
        wav=synth.wav,
        transcript=transcript.text,
        score=_score_transcript(reference_text, transcript.text, language),
        language=language,
        seed=EVAL_SEED,
        synthesis_s=synth.synthesis_s,
        transcribe_s=transcribe_s,
        model_size=model_size,
        transcriber_name=transcriber_name,
        # The real synthesize fills WARNING_NO_EOS / WARNING_SKIPPED_WORDS
        # ("no_eos" / "skipped_words"); stubs leave the mapping empty and
        # both counts default to 0. (Literals keep the runner import-light:
        # synthesize is imported lazily in run_eval, not at module top.)
        warnings_no_eos=synth.warn_counts.get("no_eos", 0),
        warnings_skipped_words=synth.warn_counts.get("skipped_words", 0),
        notes="" if transcript.text.strip() else _SILENCE_NOTE,
        chunk_lines=list(synth.run_lines),
    )
    _write_log(
        result,
        reference_text,
        synth.chunk_stats,
        source_sha256=synth.source_sha256,
        high_validation=high_validation,
        postproc=postproc,
    )
    return result


def _confirm_drops(
    result: SampleResult | ValidationRecord,
    reference_text: str,
    language: str,
    transcriber: Transcriber,
    synthesize_for_sample: Callable[..., Path],
    best_fast: bool = False,
) -> None:
    """Re-synthesize + re-score one drop candidate at each :data:`CONFIRM_SEEDS`.

    Runs ONLY on the main/synthesis lane — never inside the transcription
    worker thread (pocket-tts stays single-lane). A seed-0 drop proves
    capability, not consistency; the confirm seed decides WARN vs FAIL.
    Each seed re-synthesizes the FULL passage to a distinct
    ``<stem>.confirm-seed<N>.wav`` (the kept seed-0 WAV is never clobbered),
    with a FRESH warnings dict (its no_eos counts never merge into the
    sample's) and a fresh Score via the shared scoring helper. Infra
    failures are swallowed into notes: nothing is recorded for the failed
    seed and the sample keeps its unconfirmed WARN. (The parked Qwen
    second-ASR follow-up slots in here as an alternative ``confirmer``.)
    """
    for seed in CONFIRM_SEEDS:
        confirm_wav = result.wav.with_name(f"{result.wav.stem}.confirm-seed{seed}.wav")
        warn_counts: dict = {}
        kwargs: dict = {}
        if best_fast and _takes_kwarg(synthesize_for_sample, "best_fast"):
            kwargs["best_fast"] = True
        try:
            synthesize_for_sample(
                result.sample,
                reference_text,
                language,
                seed=seed,
                out_wav=confirm_wav,
                warnings=warn_counts,
                **kwargs,
            )
            transcript = transcriber.transcribe(confirm_wav, language)
            confirm_score = _score_transcript(reference_text, transcript.text, language)
        except Exception:  # noqa: BLE001 — infra noise must not fail the eval
            result.notes = "; ".join(filter(None, [result.notes, "confirm-synthesis-failed"]))
            continue
        result.confirm_seeds.append(seed)
        result.confirm_results.append("dropped" if confirm_score.dropped_sentences else "clean")
        result.confirmed = any(outcome == "dropped" for outcome in result.confirm_results)


def _run_validation(
    result: SampleResult,
    language: str,
    transcriber: Transcriber,
    synthesize_for_sample: Callable[..., Path],
    high_validation: int,
    only: list[str] | None = None,
    progress: ProgressFn = None,
    best_fast: bool = False,
) -> None:
    """Synthesize + transcribe + score the validation passages (plan todo 7).

    Runs ONLY on the main lane, after a sample's main pass (and its confirm
    pass, if any) is final — the same lane/order discipline as the confirm
    drain. Trigger scope: main verdict PASS or REVIEW only (derived BEFORE
    the worst-wins overlay — validation never triggers off an already-FAIL
    or WARN main); ``high_validation >= 1`` gates the whole loop. Level 1
    synthesizes clara, level 2 adds hard-stress; each passage reuses the
    main pass's synthesis call shape (seed 0, chunk_stats, warnings dict)
    and the shared scoring entry point. A dropped sentence in a validation
    passage triggers the SAME confirm-seed flow per passage (any
    confirm-seed drop = FAIL, all clean = WARN, confirm-synthesis failure
    keeps WARN with a note) by duck-typing into :func:`_confirm_drops` —
    the record carries the fields it reads/mutates. Reserved WAV names:
    ``<stem>-pocket_tts.<passage>.wav`` and per-passage confirms
    ``<stem>-pocket_tts.<passage>.confirm-seed<N>.wav`` next to the kept
    main WAV. Infra failure on one passage is swallowed into that record's
    notes; the record scores the empty transcript (every reference word
    missing -> FAIL), so the worst-wins overlay stays honest without
    special cases.

    ``only`` (plan T4, partial incremental resume) restricts the loop to
    the named passages — the partial drains pass ``partial_missing`` so a
    cached main is never re-synthesized and fresh passages are appended to
    the hydrated records. ``None`` (every existing caller) keeps the
    all-required behavior byte-identical. The filter sits at the loop head
    so both append arms and the per-passage confirm flow are covered by
    one check.
    """
    if high_validation < 1:
        return
    if result.verdict not in ("PASS", "REVIEW"):
        return
    # Reserved name derives from the SAMPLE stem (fixed convention), placed
    # next to the kept main WAV (T4 directory rule: next to the input for
    # sidecar samples, eval_out/audio/ otherwise).
    stem = f"{Path(result.sample).stem}-pocket_tts"
    for level, (passage_id, passage_text) in enumerate(
        VALIDATION_PASSAGES[:high_validation], start=1
    ):
        if only is not None and passage_id not in only:
            continue
        wav = result.wav.with_name(f"{stem}.{passage_id}.wav")
        started = time.perf_counter()
        warn_counts: dict = {}
        chunk_stats: list = []
        synth_kwargs: dict = {"chunk_stats": chunk_stats}
        if best_fast and _takes_kwarg(synthesize_for_sample, "best_fast"):
            synth_kwargs["best_fast"] = True
        try:
            synth_wav = synthesize_for_sample(
                result.sample,
                passage_text,
                language,
                seed=EVAL_SEED,
                out_wav=wav,
                warnings=warn_counts,
                **synth_kwargs,
            )
            t_started = time.perf_counter()
            transcript = transcriber.transcribe(Path(synth_wav), language)
            transcribe_s = time.perf_counter() - t_started
        except Exception:  # noqa: BLE001 — infra noise must not fail the eval
            _live(f"validation synthesis failed: {result.name} [{passage_id}]")
            if progress is not None:
                progress(f"L{level} {passage_id}")
            result.validation.append(
                ValidationRecord(
                    passage=passage_id,
                    reference_text=passage_text,
                    sample=result.sample,
                    wav=wav,
                    transcript="",
                    score=_score_transcript(passage_text, "", language),
                    synthesis_s=time.perf_counter() - started,
                    transcribe_s=0.0,
                    notes="validation-synthesis-failed",
                )
            )
            continue
        record = ValidationRecord(
            passage=passage_id,
            reference_text=passage_text,
            sample=result.sample,
            wav=Path(synth_wav),
            transcript=transcript.text,
            score=_score_transcript(passage_text, transcript.text, language),
            synthesis_s=time.perf_counter() - started,
            transcribe_s=transcribe_s,
            notes="" if transcript.text.strip() else _SILENCE_NOTE,
        )
        if record.score.dropped_sentences:
            _confirm_drops(
                record,
                passage_text,
                language,
                transcriber,
                synthesize_for_sample,
                best_fast=best_fast,
            )
        if progress is not None:
            progress(f"L{level} {passage_id}")
        result.validation.append(record)


@dataclass
class _CachedHit:
    """One resume hit's re-parsed artifacts: block result + ranking row.

    ``result`` stands in :func:`run_eval`'s returned list and re-renders
    the stdout block via the full-body parse — byte-identical to a fresh
    run for a log hit (``block`` None). A yaml-only hit sets ``block`` to
    the pre-rendered REDUCED block (never ``_sample_block`` output) and
    ``row`` feeds :func:`_ranking_table` ONLY — built from the log
    headers or the sidecar ``qa``, never from re-derived verdicts or
    body lists.
    """

    result: SampleResult
    row: _ParsedRow
    block: str | None = None


def _cached_block(planned: _Planned, result: SampleResult) -> str:
    """One sample's stdout block: a cached REDUCED block or the full render."""
    if planned.cached is not None and planned.cached.block is not None:
        return planned.cached.block
    return _sample_block(result)


@dataclass
class _Planned:
    """One sample's up-front plan: paths, source hash, resume decision.

    Built in sample order on the main thread BEFORE any synthesis or lane
    split, so ``thread=2`` skip decisions match ``thread=1`` and stdout
    stays byte-identical. ``cached`` is set on a resume hit; an
    unparseable hit stays ``None`` and the sample re-processes (never a
    crash). ``rating_skipped`` marks a sample the ``min_rating`` gate
    filtered out BEFORE the resume decision (plan todo 5): it never
    synthesizes, writes, emits a stdout block, or feeds a table row —
    ``cached`` is always ``None`` there and ``source_sha256`` stays empty
    (the input bytes were never read).
    """

    sample: Path
    name: str
    wav: Path
    log: Path
    source_sha256: str
    # The sidecar `<stem>.yaml` when it existed at planning time (T5: the
    # inscription target); None = the sample is not yaml-bearing.
    sidecar: Path | None = None
    cached: _CachedHit | None = None
    # Plan T3 partial incremental resume: set together on a PARTIAL plan —
    # a main-pass hit whose required validation is only partly cached.
    # ``partial_result`` hydrates main + the fresh present passages from
    # the cached log (the same ``_cached_hit`` path a full hit uses);
    # ``partial_missing`` names the passages still to synthesize, in level
    # order. ``cached`` stays None on a partial (the full-hit contract is
    # untouched by construction), and both fields stay at their defaults
    # on full hits, misses, rating skips, and ``--force`` runs. Never
    # emitted with an empty ``partial_missing`` (an empty missing list
    # routes to the full-hit arm instead).
    partial_result: SampleResult | None = None
    partial_missing: list[str] = field(default_factory=list)
    rating_skipped: bool = False


def _read_user_rating(sidecar: Path | None) -> int | None:
    """The sidecar's top-level ``user_rating`` (sibling of ``qa``), or ``None``.

    The ``min_rating`` gate's input (plan todo 5): a tolerant read in the
    same discipline as :func:`read_eval_state` — a missing sidecar file
    (``None``), missing pyyaml, unreadable/corrupt file, non-mapping root,
    absent key, or a non-int / bool value all read as unrated (``None`` →
    the sample is skipped). The int-but-not-bool convention matches
    ``apply_machine_rating`` (the eval never writes a bool rating).
    """
    if sidecar is None:
        return None
    try:
        import yaml
    except ImportError:
        return None
    try:
        data = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    if not isinstance(data, dict):
        return None
    rating = data.get("user_rating")
    if isinstance(rating, bool) or not isinstance(rating, int):
        return None
    return rating


def _skip_hit(
    sample: Path, planned_log: Path, name: str, fingerprint: str, source_sha256: str
) -> bool:
    """Per-sample resume hit: the planned log validates with current inputs.

    Skip iff ``parse_log_headers`` accepts the log (all required headers,
    ``sample:`` match) AND its fingerprint/source hash equal the current
    values. Anything else — missing, corrupt, old-format, stale, name
    mismatch — is a miss: full re-process, never a crash. (The yaml-sidecar
    check, :func:`_yaml_hit`, is the fallback branch at the run_eval call
    site: a sidecar hit skips even when the log is absent, and a valid
    planned log still takes precedence over the sidecar for the row source.)
    """
    headers = parse_log_headers(planned_log, name)
    return (
        headers is not None
        and headers["fingerprint"] == fingerprint
        and headers["source_sha256"] == source_sha256
    )


def _yaml_hit(sample: Path, fingerprint: str, source_sha256: str) -> dict | None:
    """Sidecar skip-check: the sidecar's ``qa`` matches the current run.

    Reads the ``<stem>.yaml`` next to the input (:func:`find_sidecar` —
    never created) and requires ``qa.eval_fingerprint == fingerprint`` AND
    ``qa.source_sha256 == source_sha256``. Any absence/corruption/shape
    failure is ``None`` — a no-hit that re-processes, never a raise.
    """
    sidecar = find_sidecar(sample)
    if sidecar is None:
        return None
    state = read_eval_state(sidecar)
    if (
        state is None
        or state["eval_fingerprint"] != fingerprint
        or state["source_sha256"] != source_sha256
    ):
        return None
    return state


def _yaml_cached_hit(
    sample: Path, name: str, wav: Path, log: Path, language: str, state: dict
) -> _CachedHit:
    """Build one yaml-only resume hit's REDUCED block + ranking row from ``qa``.

    The sidecar validated but the planned log is absent/invalid, so the
    stdout block is the explicitly-NOT-byte-identical REDUCED block
    (``=== name ===``, ``score:``, count-only ``dropped (N):``,
    ``confirm: cached``, the planned ``log:`` path) and the ranking row
    sorts on the 1-decimal rounded percents like log rows — never the raw
    ``qa`` floats, so one table never mixes precisions. The block result's
    score carries count-correct placeholder lists (only ``len()`` is read);
    the verdict is the sidecar's ``eval_verdict`` via ``verdict_override``
    — never re-derived.
    """
    block = "\n".join(
        [
            f"=== {name} ===",
            (
                f"score: WER {_pct(state['wer'])} (S{state['mispronounced']}"
                f" D{state['missing']} I{state['extra']})  CER {_pct(state['cer'])}"
                f"   verdict: {state['verdict']}"
            ),
            f"dropped ({state['dropped']}):",
            "confirm: cached",
            f"log: {log}",
        ]
    )
    row = _ParsedRow(
        name=name,
        wer=round(state["wer"] * 100, 1) / 100.0,
        cer=round(state["cer"] * 100, 1) / 100.0,
        missed=state["missing"],
        dropped=state["dropped"],
        verdict=state["verdict"],
        # The sidecar qa block carries main-pass facts only (todo 10 owns
        # the validation merge): overall == main, so the row never marks.
        main_wer=round(state["wer"] * 100, 1) / 100.0,
        main_cer=round(state["cer"] * 100, 1) / 100.0,
    )
    result = SampleResult(
        sample=sample,
        name=name,
        log=log,
        wav=wav,
        transcript="",
        score=Score(
            wer=state["wer"],
            cer=state["cer"],
            mispronounced=[("", "")] * state["mispronounced"],
            missing=[""] * state["missing"],
            extra=[""] * state["extra"],
            phrase_recall={},
            dropped_sentences=[""] * state["dropped"],
        ),
        language=language,
        seed=EVAL_SEED,
        synthesis_s=0.0,
        transcribe_s=0.0,
        verdict_override=state["verdict"],
    )
    return _CachedHit(result=result, row=row, block=block)


#: The auditable degradation marker every sidecar-hydrated validation
#: record carries in the re-written log (plan T5: the sidecar carries no
#: per-passage transcripts; future log-hits serve these sections as cached).
_SIDECAR_RESCUE_NOTE = "transcript-not-cached (sidecar rescue)"


def _yaml_partial_hit(
    sample: Path,
    name: str,
    wav: Path,
    log: Path,
    language: str,
    state: dict,
    reference_text: str,
    model_size: str,
    transcriber_name: str,
) -> SampleResult:
    """Hydrate one sidecar-source PARTIAL result (plan T5).

    The log is absent/invalid but the sidecar's ``qa`` block matches the
    current run, so the main pass is hydrated from ``qa`` — metrics, the
    cached ``asr.transcript``, count-correct placeholder lists (only
    ``len()`` is read) and the sidecar's raw ``eval_verdict`` via
    ``verdict_override`` — and every PRESENT validation entry (freshness
    already decided by :func:`_sidecar_validation_missing`) becomes a
    :class:`ValidationRecord` mirroring ``_cached_hit``'s placeholder-list
    pattern: transcript ``""``, timings ``0.0`` (the ``_cached_hit``
    zeroing precedent) and the :data:`_SIDECAR_RESCUE_NOTE` marker, so the
    re-written log stays an auditable cache source. The records keep their
    sidecar verdicts via ``verdict_override`` — never re-derived. The
    T4 drains synthesize exactly ``partial_missing`` onto this result.
    """
    stem = f"{Path(sample).stem}-pocket_tts"
    passage_texts = dict(VALIDATION_PASSAGES)
    validation: list[ValidationRecord] = [
        ValidationRecord(
            passage=entry["passage"],
            reference_text=passage_texts.get(entry["passage"], ""),
            sample=sample,
            wav=wav.with_name(f"{stem}.{entry['passage']}.wav"),
            transcript="",
            score=Score(
                wer=entry["wer"],
                cer=entry["cer"],
                mispronounced=[("", "")] * entry["mispronounced"],
                missing=[""] * entry["missing"],
                extra=[""] * entry["extra"],
                phrase_recall={},
                dropped_sentences=[""] * entry["dropped"],
            ),
            synthesis_s=0.0,
            transcribe_s=0.0,
            notes=_SIDECAR_RESCUE_NOTE,
            verdict_override=entry["verdict"],
        )
        for entry in state["validation"]
    ]
    return SampleResult(
        sample=sample,
        name=name,
        log=log,
        wav=wav,
        transcript=state["transcript"],
        score=Score(
            wer=state["wer"],
            cer=state["cer"],
            mispronounced=[("", "")] * state["mispronounced"],
            missing=[""] * state["missing"],
            extra=[""] * state["extra"],
            phrase_recall={},
            dropped_sentences=[""] * state["dropped"],
        ),
        language=language,
        seed=EVAL_SEED,
        synthesis_s=0.0,
        transcribe_s=0.0,
        model_size=model_size,
        transcriber_name=transcriber_name,
        confirm_cached=True,
        verdict_override=state["verdict"],
        validation=validation,
    )


def _sidecar_validation_missing(
    state: dict,
    validation_level: int,
    reference_text: str,
    language: str,
    model_size: str,
    transcriber_name: str,
    postproc: bool = False,
) -> list[str]:
    """Per-passage validation freshness from the sidecar — MISSING passages.

    The sidecar sibling of :func:`validation_resume_hit` (plan T5): level 0
    requires nothing (``[]``), level 1 requires a fresh clara entry, level 2
    adds hard-stress. An entry is PRESENT only when its ``passage`` id
    matches AND its parsed ``eval_fingerprint`` equals
    :func:`compute_passage_fingerprint` for the current inputs — a
    missing/stale entry fp marks that passage missing (it re-synthesizes).
    """
    required = [passage_id for passage_id, _ in VALIDATION_PASSAGES[:validation_level]]
    if not required:
        return []
    passage_texts = dict(VALIDATION_PASSAGES)
    by_id = {entry["passage"]: entry for entry in state["validation"]}
    missing: list[str] = []
    for passage_id in required:
        entry = by_id.get(passage_id)
        passage_text = passage_texts.get(passage_id)
        if entry is None or passage_text is None:
            missing.append(passage_id)
            continue
        current_fp = compute_passage_fingerprint(
            reference_text,
            language,
            model_size,
            transcriber_name,
            passage_id,
            passage_text,
            postproc=postproc,
        )
        if entry["eval_fingerprint"] != current_fp:
            missing.append(passage_id)
    return missing


def _cached_hit(
    sample: Path, name: str, log: Path, wav: Path, headers: dict, body: dict, language: str
) -> _CachedHit:
    """Rebuild one skipped sample's block result + ranking row from its log.

    The block result's score comes from the parsed 1-decimal log percents
    (byte-identical to a fresh run's rendering by construction) and the
    verdict is the log's parsed value via ``verdict_override`` — never
    re-derived. Language/seed/timings are display-irrelevant on the
    stdout block and are never re-written from a cached result. ``wav`` is
    the planned kept-WAV path (a yaml-bearing sample keeps
    ``<stem>-pocket_tts.wav`` next to the input, not ``log``'s sibling).

    Plan todo 8 closes the todo-7 seam here: the log's ``validation:``
    sections (already structurally validated by :func:`parse_log_body`)
    become real :class:`ValidationRecord`s on the result — paths re-derived
    from the planned sample/kept WAV (the same reserved-name math the
    fresh loop uses), scores rebuilt from the parsed percents with
    count-correct placeholder lists (only ``len()`` is read), per-passage
    verdicts taken from the log's ``verdict:`` values via
    ``verdict_override`` — never re-derived. With the records hydrated,
    ``validated_from_cache`` (set by the callers) now means "records were
    hydrated from the cached log": ``final_verdict``/``overall_*`` read
    correctly for resumed samples, and the stdout re-render through
    :func:`_sample_block` stays byte-identical to a fresh run.
    """
    score = Score(
        wer=headers["wer"],
        cer=headers["cer"],
        mispronounced=body["mispronounced"],
        missing=body["missing"],
        extra=body["extra"],
        phrase_recall=body["phrase_recall"],
        keyword_recall=body["keyword_recall"],
        dropped_sentences=body["dropped_sentences"],
    )
    confirm = body["confirm"]
    stem = f"{Path(sample).stem}-pocket_tts"
    validation: list[ValidationRecord] = []
    for item in body["validation"]:
        s_count, d_count, i_count, _ = item["counts"]
        record_score = Score(
            wer=item["wer"],
            cer=item["cer"],
            mispronounced=[("", "")] * s_count,
            missing=[""] * d_count,
            extra=[""] * i_count,
            phrase_recall={},
            dropped_sentences=[""] * item["dropped"],
        )
        validation.append(
            ValidationRecord(
                passage=item["passage"],
                reference_text=item["reference_text"],
                sample=sample,
                wav=wav.with_name(f"{stem}.{item['passage']}.wav"),
                transcript=item["transcript"],
                score=record_score,
                synthesis_s=0.0,
                transcribe_s=0.0,
                confirm_seeds=[seed for seed, _ in item["confirm"]],
                confirm_results=[outcome for _, outcome in item["confirm"]],
                confirmed=any(outcome == "dropped" for _, outcome in item["confirm"]),
                notes=item["notes"],
                verdict_override=item["verdict"],
            )
        )
    result = SampleResult(
        sample=sample,
        name=name,
        log=log,
        wav=wav,
        transcript=body["transcript"],
        score=score,
        language=language,
        seed=EVAL_SEED,
        synthesis_s=0.0,
        transcribe_s=0.0,
        warnings_no_eos=body["warnings_no_eos"],
        warnings_skipped_words=body["warnings_skipped_words"],
        notes=body["notes"],
        confirm_seeds=[seed for seed, _ in confirm],
        confirm_results=[outcome for _, outcome in confirm],
        confirmed=any(outcome == "dropped" for _, outcome in confirm),
        verdict_override=headers["verdict"],
        validation=validation,
    )
    row = _ParsedRow(
        name=name,
        wer=headers["overall_wer"],
        cer=headers["overall_cer"],
        missed=headers["missed_D"],
        dropped=headers["dropped_bullets"],
        verdict=headers["overall_verdict"],
        main_wer=headers["wer"],
        main_cer=headers["cer"],
    )
    return _CachedHit(result=result, row=row)


def _qa_payload_values(
    *,
    wer: float,
    cer: float,
    asr_model: str,
    asr_transcript: str,
    asr_language: str,
    asr_audio: Path | str,
    eval_verdict: str,
    wer_fail: bool,
    wer_review: bool,
    drop_confirmed: bool,
    keyword_miss: bool,
    drop_present: bool,
    eval_counts: dict[str, int],
    source_sha256: str,
    eval_fingerprint: str,
    notes: str,
    validation: list[dict] | None = None,
    overall_wer: float | None = None,
    overall_cer: float | None = None,
) -> dict:
    """The sidecar payload from explicit values — the shared fresh/backfill shape.

    Both inscription paths (a fresh :class:`SampleResult` and a log-hit
    backfill from parsed headers/body) build the exact same payload dict
    through this helper, so the runner→yaml_sidecar contract has one
    construction site. Cause facts are derived by the caller from the raw
    WER and the confirm/keyword/drop state — never from rounded display
    values. The plan-todo-10 additive keys: ``validation`` (one entry per
    passage, level order, each entry self-shaped for :func:`_build_qa`
    and carrying the run's fingerprint) and ``overall_wer``/
    ``overall_cer`` (the todo-7 max properties); defaults fall back to no
    validation and overall == main.
    """
    return {
        "wer": wer,
        "cer": cer,
        "asr_model": asr_model,
        "asr_transcript": asr_transcript,
        "asr_language": asr_language,
        "asr_audio": str(asr_audio),
        "eval_verdict": eval_verdict,
        "wer_fail": wer_fail,
        "wer_review": wer_review,
        "drop_confirmed": drop_confirmed,
        "keyword_miss": keyword_miss,
        "drop_present": drop_present,
        "eval_counts": eval_counts,
        "source_sha256": source_sha256,
        "eval_fingerprint": eval_fingerprint,
        "notes": notes,
        "validation": [] if validation is None else validation,
        "overall_wer": wer if overall_wer is None else overall_wer,
        "overall_cer": cer if overall_cer is None else overall_cer,
    }


def _qa_payload(
    planned: _Planned,
    result: SampleResult,
    reference_text: str,
    high_validation: int = 0,
    best_fast: bool = False,
) -> dict:
    """The sidecar-inscription payload for one completed fresh sample (T5).

    Cause facts for the verdict/token mapping come straight from the
    SampleResult (``confirm_results`` holds ``"dropped"``;
    ``keyword_recall`` has a miss) plus the raw WER — never from the
    rounded display values. Plan todo 10: ``result.validation`` feeds the
    additive payload keys — each entry mirrors one :class:`ValidationRecord`
    (raw score floats, the record's verdict tier, count dict) and carries
    that passage's per-passage fingerprint (v3, plan T2; the key name is
    the unchanged external contract); ``overall_wer``/``overall_cer`` read
    straight off the todo-7 max properties, never recomputed.
    """
    s = result.score
    fingerprint = compute_eval_fingerprint(
        reference_text,
        result.language,
        result.model_size,
        result.transcriber_name,
        postproc=best_fast,
    )
    validation = [
        {
            "passage": record.passage,
            "wer": record.score.wer,
            "cer": record.score.cer,
            "eval_verdict": record.verdict,
            "eval_counts": {
                "mispronounced": len(record.score.mispronounced),
                "missing": len(record.score.missing),
                "extra": len(record.score.extra),
                "dropped": len(record.score.dropped_sentences),
            },
            "eval_fingerprint": compute_passage_fingerprint(
                reference_text,
                result.language,
                result.model_size,
                result.transcriber_name,
                record.passage,
                record.reference_text,
                postproc=best_fast,
            ),
        }
        for record in result.validation
    ]
    return _qa_payload_values(
        wer=s.wer,
        cer=s.cer,
        asr_model=f"{result.transcriber_name}:{result.model_size}",
        asr_transcript=result.transcript,
        asr_language=result.language,
        asr_audio=result.wav,
        eval_verdict=result.verdict,
        wer_fail=s.wer >= FAIL_WER_ABOVE,
        wer_review=s.wer > REVIEW_WER_ABOVE,
        drop_confirmed="dropped" in result.confirm_results,
        keyword_miss=any(not hit for hit in s.keyword_recall.values()),
        drop_present=bool(s.dropped_sentences),
        eval_counts={
            "mispronounced": len(s.mispronounced),
            "missing": len(s.missing),
            "extra": len(s.extra),
            "dropped": len(s.dropped_sentences),
        },
        source_sha256=planned.source_sha256,
        eval_fingerprint=fingerprint,
        notes=result.notes,
        validation=validation,
        overall_wer=result.overall_wer,
        overall_cer=result.overall_cer,
    )


def _backfill_sidecar(
    sidecar: Path | None,
    wav: Path,
    headers: dict,
    body: dict,
    source_sha256: str,
    fingerprint: str,
    language: str,
    model_size: str,
    transcriber_name: str,
) -> None:
    """Heal a sidecar missing a current ``qa`` block from its cached log.

    Log-hit skips never re-synthesize, so a yaml-bearing sample whose
    sidecar lacks a current ``qa`` block (exactly the interrupted-run case:
    the log is fresh but the inscription never happened) is rebuilt here
    from the parsed log headers/body — the same payload shape as a fresh
    inscription. Plan todo 10: the validation entries come from the same
    parsed ``body["validation"]`` the ``_cached_hit`` hydration consumes
    (never a separate re-parse); a log without sections yields ``[]``
    (current-run-wins empty) and the ``overall_wer``/``overall_cer``
    headers carry main fallbacks on pre-todo-8 logs — an absent section
    never crashes the backfill. A sidecar whose ``qa.eval_fingerprint``
    already matches is left untouched (no rewrite), and an
    unreadable/corrupt sidecar is left alone
    (:func:`yaml_sidecar.backfill_needed` — the never-overwrite policy).
    Never creates a sidecar; :func:`write_eval_yaml` never raises.
    """
    if sidecar is None or not backfill_needed(sidecar, fingerprint):
        return
    wer = headers["wer"]
    validation = [
        {
            "passage": item["passage"],
            "wer": item["wer"],
            "cer": item["cer"],
            "eval_verdict": item["verdict"],
            "eval_counts": {
                "mispronounced": item["counts"][0],
                "missing": item["counts"][1],
                "extra": item["counts"][2],
                "dropped": item["dropped"],
            },
            # The parsed per-passage fp (v3, plan T2): the backfill rebuilds
            # the exact payload a fresh inscription would have written.
            "eval_fingerprint": item["fingerprint"],
        }
        for item in body.get("validation", ())
    ]
    write_eval_yaml(
        sidecar,
        _qa_payload_values(
            wer=wer,
            cer=headers["cer"],
            asr_model=f"{transcriber_name}:{model_size}",
            asr_transcript=body["transcript"],
            asr_language=language,
            asr_audio=wav,
            eval_verdict=headers["verdict"],
            wer_fail=wer >= FAIL_WER_ABOVE,
            wer_review=wer > REVIEW_WER_ABOVE,
            drop_confirmed=any(outcome == "dropped" for _, outcome in body["confirm"]),
            keyword_miss=any(not hit for hit in body["keyword_recall"].values()),
            drop_present=headers["dropped_bullets"] > 0,
            eval_counts={
                "mispronounced": len(body["mispronounced"]),
                "missing": len(body["missing"]),
                "extra": len(body["extra"]),
                "dropped": headers["dropped_bullets"],
            },
            source_sha256=source_sha256,
            eval_fingerprint=fingerprint,
            notes=body["notes"],
            validation=validation,
            overall_wer=headers["overall_wer"],
            overall_cer=headers["overall_cer"],
        ),
    )


def _inscribe_sidecar(
    planned: _Planned,
    result: SampleResult,
    reference_text: str,
    high_validation: int = 0,
    best_fast: bool = False,
) -> None:
    """Merge one fresh sample's ``qa`` block into its sidecar (plan T5).

    Called per sample, immediately after its fresh/``--force`` result is
    final (thread=1: right after ``_run_one``, i.e. post-validation;
    thread=2: at collection, after the confirm drain re-writes the log,
    and after the validation drain when validation records landed) — an
    interrupted run never loses the inscriptions of already-completed
    samples. Yaml-bearing samples only; skipped samples are never
    inscribed. :func:`write_eval_yaml` never raises: a missing pyyaml or
    an unreadable sidecar warns on stderr and the eval continues.
    """
    if planned.sidecar is None or planned.cached is not None:
        return
    write_eval_yaml(
        planned.sidecar, _qa_payload(planned, result, reference_text, high_validation, best_fast)
    )


def _run_one(
    planned: _Planned,
    reference_text: str,
    language: str,
    transcriber: Transcriber,
    synthesize_for_sample: Callable[..., Path],
    model_size: str,
    transcriber_name: str,
    high_validation: int = 0,
    progress: ProgressFn = None,
    best_fast: bool = False,
    print_chunks: bool = False,
) -> SampleResult:
    """Synthesize + transcribe + score one planned sample, and write its .log."""
    chunk_stats: list = []
    synth = _synthesize_sample(
        planned.sample,
        planned.name,
        planned.wav,
        reference_text,
        language,
        synthesize_for_sample,
        source_sha256=planned.source_sha256,
        chunk_stats=chunk_stats,
        progress=progress,
        best_fast=best_fast,
        collect_run_lines=print_chunks,
    )
    result = _finish_sample(
        synth,
        reference_text,
        language,
        planned.log,
        transcriber,
        model_size=model_size,
        transcriber_name=transcriber_name,
        high_validation=high_validation,
        postproc=best_fast,
    )
    if result.score.dropped_sentences:
        # Confirm inline on the main lane, then re-write the log so the
        # verdict/confirm sections reflect the post-confirm state.
        _confirm_drops(
            result,
            reference_text,
            language,
            transcriber,
            synthesize_for_sample,
            best_fast=best_fast,
        )
        _write_log(
            result,
            reference_text,
            synth.chunk_stats,
            source_sha256=synth.source_sha256,
            high_validation=high_validation,
            postproc=best_fast,
        )
    # Validation (plan todo 7): main-lane, after the main pass + confirm are
    # final. Trigger scope is the MAIN verdict (PASS/REVIEW only), derived
    # before any worst-wins overlay.
    _run_validation(
        result,
        language,
        transcriber,
        synthesize_for_sample,
        high_validation,
        progress=progress,
        best_fast=best_fast,
    )
    if result.validation:
        # Re-write the log with the validation sections (todo 8): the
        # pre-validation writes above render a byte-stable prefix, and the
        # same chunk_stats/source hash keep the main-passage portion
        # identical across all writes.
        _write_log(
            result,
            reference_text,
            synth.chunk_stats,
            source_sha256=synth.source_sha256,
            high_validation=high_validation,
            postproc=best_fast,
        )
    return result


#: Supported ``thread`` values for :func:`run_eval`: 1 runs samples strictly
#: sequentially, 2 overlaps synthesis of sample N+1 with transcription of
#: sample N (one lane per stage). pocket-tts is not thread-safe, so
#: synthesis stays single-lane: higher lane counts would only parallelize
#: transcription, which is never the bottleneck, and are rejected.
_SUPPORTED_THREADS = (1, 2)


def _run_pipelined(
    plans: list[_Planned],
    reference_text: str,
    language: str,
    transcriber: Transcriber,
    synthesize_for_sample: Callable[..., Path],
    model_size: str,
    transcriber_name: str,
    emit: Callable[[str], None] | None,
    high_validation: int = 0,
    progress_for: Callable[[str, int], ProgressFn] | None = None,
    best_fast: bool = False,
    print_chunks: bool = False,
) -> list[SampleResult | None]:
    """Overlap synthesis and transcription across samples (``thread=2``).

    The main thread synthesizes each non-cached plan and queues it while
    one worker transcribes + scores + logs in FIFO order (results land in
    their sample-order slot, so cached plans interleaved up front keep
    the sequential order). Rating-skipped plans never synthesize and keep
    their slot ``None`` — no stdout block, no table row. Blocks are
    buffered: after the synthesis loop ends, one drain pass on the main
    lane confirms each dropped-sentence candidate in sample order
    (re-synthesis never runs in the worker thread), then the buffered
    blocks flush in sample order — stdout stays byte-identical to the
    sequential run; only the stderr liveness lines interleave. A worker
    failure is re-raised in the main thread after the worker is joined; a
    synthesis failure releases the worker (sentinel) before propagating,
    so neither side can hang. Returns the slot list aligned with
    ``plans`` (``None`` for rating-skipped slots).
    """
    pending: queue.Queue = queue.Queue()
    done: queue.Queue = queue.Queue()

    def transcribe_all() -> None:
        try:
            while True:
                job = pending.get()
                if job is None:
                    return
                index, synth, log = job
                done.put(
                    (
                        index,
                        _finish_sample(
                            synth,
                            reference_text,
                            language,
                            log,
                            transcriber,
                            model_size=model_size,
                            transcriber_name=transcriber_name,
                            high_validation=high_validation,
                            postproc=best_fast,
                        ),
                    )
                )
        except BaseException as exc:  # noqa: BLE001 — re-raised by the main thread
            done.put(exc)

    collected: list[SampleResult | None] = [None] * len(plans)
    stats_by_index: dict[int, list] = {}

    def collect(item: tuple[int, SampleResult] | BaseException) -> None:
        if isinstance(item, BaseException):
            raise item
        index, value = item
        collected[index] = value
        # Main thread only (the worker only ever puts into `done`): inscribe
        # as soon as the result lands, so an interrupt during later
        # synthesis keeps every completed sample's sidecar.
        _inscribe_sidecar(plans[index], value, reference_text, high_validation)

    worker = threading.Thread(target=transcribe_all, name="eval-transcribe", daemon=True)
    worker.start()
    try:
        try:
            for index, planned in enumerate(plans):
                if planned.rating_skipped:
                    continue  # the slot stays None: never synthesized
                if planned.cached is not None:
                    collected[index] = planned.cached.result
                    continue
                if planned.partial_result is not None:
                    # Partial plan (plan T4): the hydrated main is already
                    # final — skip synthesis entirely. The slot's chunk
                    # stats are empty (chunk rows are not recoverable from
                    # the parsed log, so the re-written log's ``chunks:``
                    # section renders ``<none>`` — log-only, stdout-neutral
                    # documented deviation); the validation drain below
                    # synthesizes only ``partial_missing``.
                    stats_by_index[index] = []
                    # The hydrated result IS this slot's finished main: the
                    # completion barrier below waits on every non-rating-skipped
                    # slot, and nothing is ever queued to `pending` for a
                    # partial slot.
                    collected[index] = planned.partial_result
                    continue
                chunk_stats: list = []
                stats_by_index[index] = chunk_stats
                synth = _synthesize_sample(
                    planned.sample,
                    planned.name,
                    planned.wav,
                    reference_text,
                    language,
                    synthesize_for_sample,
                    source_sha256=planned.source_sha256,
                    chunk_stats=chunk_stats,
                    progress=progress_for(planned.name, 1) if progress_for else None,
                    best_fast=best_fast,
                    collect_run_lines=print_chunks,
                )
                pending.put((index, synth, planned.log))
                while True:
                    try:
                        item = done.get_nowait()
                    except queue.Empty:
                        break
                    collect(item)
        except BaseException:
            pending.put(None)  # release the worker before propagating
            raise
        else:
            pending.put(None)
        # Rating-skipped slots stay None forever — never waited on.
        while any(
            result is None and not planned.rating_skipped
            for planned, result in zip(plans, collected)
        ):
            collect(done.get())
    finally:
        worker.join()
    # Confirm drain pass: one pass on the main lane, in sample order, then
    # the buffered blocks flush in the same order (byte-identical stdout).
    for index, planned in enumerate(plans):
        result = collected[index]
        if (
            planned.cached is None
            and planned.partial_result is None
            and result is not None
            and result.score.dropped_sentences
        ):
            # Partials are excluded: the hydrated main's confirm state is
            # already final from the cached log — re-confirming would
            # re-synthesize the main passage (plan T4).
            _confirm_drops(
                result,
                reference_text,
                language,
                transcriber,
                synthesize_for_sample,
                best_fast=best_fast,
            )
            _write_log(
                result,
                reference_text,
                stats_by_index[index],
                source_sha256=planned.source_sha256,
                high_validation=high_validation,
                postproc=best_fast,
            )
            # The confirm pass changed verdict/notes after the collection-time
            # inscription — re-inscribe with the final state.
            _inscribe_sidecar(planned, result, reference_text, high_validation, best_fast)
    # Validation drain pass (plan todo 7): same main-lane, sample-order
    # discipline as the confirm drain — no un-ordered emits, no lane
    # restructuring (todo 9's parity preconditions stay intact). Cached
    # (resume-hit) samples never re-synthesize here; todo 8's hydration in
    # ``_cached_hit`` already gave their results the log's validation
    # records.
    for index, planned in enumerate(plans):
        result = collected[index]
        if planned.cached is not None:
            # Same verdict-gated flag as the thread=1 cached arm: a WARN/FAIL
            # main never validated, so its main-hit resume must not claim it.
            if result is not None and high_validation >= 1 and result.verdict in ("PASS", "REVIEW"):
                result.validated_from_cache = True
            continue
        if result is not None:
            if planned.partial_result is not None:
                # Partial plan (plan T4): the hydrated main + fresh present
                # passages are already final — synthesize ONLY the missing
                # passages onto the hydrated result, then the same
                # write-log + re-inscribe sequence the fresh arm uses.
                # ``stats_by_index[index]`` is ``[]`` (synthesis was
                # skipped), so the re-written log's ``chunks:`` renders
                # ``<none>`` — the documented log-only deviation.
                _run_validation(
                    result,
                    language,
                    transcriber,
                    synthesize_for_sample,
                    high_validation,
                    only=planned.partial_missing,
                    progress=progress_for(planned.name, len(planned.partial_missing))
                    if progress_for
                    else None,
                    best_fast=best_fast,
                )
            else:
                _run_validation(
                    result,
                    language,
                    transcriber,
                    synthesize_for_sample,
                    high_validation,
                    progress=progress_for(planned.name, 0) if progress_for else None,
                    best_fast=best_fast,
                )
            if result.validation:
                # Re-write the log with the validation sections (todo 8),
                # same args as the confirm-drain rewrite so the log's
                # main-passage portion stays byte-stable across writes.
                _write_log(
                    result,
                    reference_text,
                    stats_by_index[index],
                    source_sha256=planned.source_sha256,
                    high_validation=high_validation,
                    postproc=best_fast,
                )
                # The validation records postdate the collection-time
                # inscription (its payload carried none yet) — re-inscribe
                # with the final state, mirroring the confirm drain above
                # (cached slots never enter this arm; rating-skipped slots
                # stay None and are skipped by the result guard).
                _inscribe_sidecar(planned, result, reference_text, high_validation, best_fast)
    if emit is not None:
        for planned, result in zip(plans, collected):
            if result is None:
                continue  # rating-skipped: no stdout block
            emit(_cached_block(planned, result))
    return collected


def run_eval(
    samples: list[Path],
    reference_text: str,
    language: str,
    outdir: Path,
    transcriber: Transcriber,
    quiet: bool = False,
    root: Path | None = None,
    thread: int = 1,
    model_size: str = "small",
    transcriber_name: str = "faster-whisper",
    force: bool = False,
    # T5 owns min_rating behavior (plan todo 5, implemented here);
    # high_validation feeds the fingerprint (todo 6) and the validation
    # loop consumes it (plan todo 7).
    high_validation: int = 0,
    min_rating: int | None = None,
    best_fast: bool = False,
    print_chunks: bool = False,
) -> list[SampleResult]:
    """Run the full eval loop over ``samples`` and return their results.

    Args:
        samples: Voice-sample audio files, processed in the given order.
            An empty list raises :class:`NoSamplesError` ("no audio files").
        reference_text: The passage every sample speaks.
        language: The pocket-tts language (also drives the WER/CER path and
            the transcriber's language mapping).
        outdir: Output folder, created on demand; WAVs land in
            ``<outdir>/audio/<stem>.wav``, logs in ``<outdir>/<stem>.log``.
            A sample with a sidecar ``<stem>.yaml`` next to it keeps its WAV
            as ``<stem>-pocket_tts.wav`` beside the input instead (plan T4).
        transcriber: Any :class:`Transcriber` (Path in, :class:`Transcript` out).
        quiet: stdout carries ONLY the ranking table (folder) or only the
            ``score:`` line (single sample). stderr liveness lines always run.
        root: The collected folder the samples came from (the CLI passes the
            input directory; None for a single file). Outputs mirror each
            sample's path relative to it (``<outdir>/sub/voice.log``), so
            same-named files in different subdirectories never collide; the
            display name is the relative path (``sub/voice.wav``).
        thread: 1 runs samples strictly sequentially (default); 2 overlaps
            synthesis of sample N+1 with transcription of sample N (one
            lane per stage — torch and CTranslate2 both release the GIL,
            and the single transcribe lane keeps completion order, so the
            output is byte-identical to ``thread=1``). Any other value
            raises :class:`ValueError` (the CLI maps it to exit 2).
        model_size: The transcriber's model size (part of the resume
            fingerprint — changing it invalidates cached logs).
        transcriber_name: The transcriber backend name (also part of the
            fingerprint; logged alongside it in the per-sample ``.log``).
        force: Reprocess every sample, ignoring cached results (the CLI's
            ``--force``). Default-off: resume is on unless this is set.
            ``--force`` lifts only the resume skip, never the rating gate.
        high_validation: The CLI's ``--high-validation`` level (0/1/2,
            default 0). Part of the resume fingerprint (plan todo 6): a
            level change invalidates cached logs exactly once. Level >= 1
            runs the plan-todo-7 validation loop after each fresh PASS/REVIEW
            main pass: level 1 synthesizes + transcribes clara, level 2 adds
            hard-stress, each record carrying the same scoring/confirm
            semantics as the main pass. A full resume hit (the log carries
            all required validation sections) skips the re-synthesis and
            marks ``validated_from_cache``; the log parser hydrates the
            records (plan todo 8, closed). A WARN/FAIL main never triggered
            validation, so its main-pass hit alone resumes at level >= 1.
        min_rating: The CLI's ``--min-rating`` rating gate (``None`` = off,
            a bare flag means 6). When set, each sample is gated BEFORE its
            resume decision: a missing/unreadable/corrupt sidecar, a
            missing or non-int ``user_rating``, and a rating below the gate
            all emit one ``skipped (rating): <name>`` stderr line and
            exclude the sample from synthesis, transcription, the stdout
            blocks, and the ranking table — its ``.log``, WAVs, and sidecar
            are left byte-untouched. The gate is selection, not scoring, so
            it is deliberately NOT part of
            :func:`compute_eval_fingerprint`'s inputs.
        best_fast: The CLI's ``--best-fast`` DSP chain (DC block ->
            high-pass -> leveling -> soft clip -> limiter, all on; mono
            only, never the CLI's stereo upmix). Applies to every synthesis
            of the run (main, validation, and confirm re-syntheses share
            one audio condition). Changes the audio and therefore the
            scores, so it IS part of :func:`compute_eval_fingerprint`'s
            inputs (v4 ``postproc`` axis).
        print_chunks: The CLI's ``--print-chunks`` display flag. A freshly
            synthesized sample's stdout block is preceded by its run lines
            (CLI ``run:``/``pause:`` format, main passage only). Display
            only — never fingerprinted, never logged — so cached hits print
            nothing and render byte-identically with or without the flag.

    Returns:
        One :class:`SampleResult` per processed sample (rating-skipped
        samples are absent), in sample order.

    Raises:
        NoSamplesError: ``samples`` is empty (the CLI maps to exit 2).
        ValueError: ``thread`` is not 1 or 2.
    """
    if not samples:
        raise NoSamplesError("no audio files")
    if thread not in _SUPPORTED_THREADS:
        raise ValueError(
            f"unsupported thread count {thread}: use 1 (sequential) or 2 "
            "(one synthesis + one transcription lane)"
        )
    outdir = Path(outdir)
    audio_dir = outdir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    # Lazy import: keeps runner import-light (synthesize pulls the pipeline
    # stack); tests stub this module attribute.
    from pocket_tts_stream.eval_harness.synthesize import synthesize_for_sample

    def emit(block: str) -> None:
        if not quiet:
            print(block, flush=True)

    # Skip decisions UP FRONT, in sample order, on the main thread — before
    # any synthesis or lane split — so thread=2 stdout stays byte-identical
    # to thread=1. Row-source precedence (plan T2/T4): a valid planned log
    # wins; the yaml-only fallback (sidecar hit with the log absent/invalid)
    # builds the row from the sidecar qa block.
    fingerprint = compute_eval_fingerprint(
        reference_text, language, model_size, transcriber_name, postproc=best_fast
    )
    plans: list[_Planned] = []
    for sample in samples:
        sample_path = Path(sample)
        # T4 placement: a sidecar-bearing sample keeps its WAV next to the
        # input as `<stem>-pocket_tts.wav` (confirm seeds derive from the
        # same path in _confirm_drops); no eval_out/audio/ copy. The
        # exists-check drives placement even under --force.
        sidecar = find_sidecar(sample_path)
        keep_wav = (
            sample_path.with_name(f"{sample_path.stem}-pocket_tts.wav")
            if sidecar is not None
            else None
        )
        name, wav, log = _plan_paths(sample_path, outdir, audio_dir, root, keep_wav=keep_wav)
        if sidecar is not None:
            _live(f"sidecar: found {sidecar}")
        else:
            _live(f"sidecar: none for {name} (qa results not inscribed)")
        # Plan todo 5 (this task): the rating gate runs FIRST, before any
        # resume decision, in sample order on the main thread. A sample
        # whose sidecar's top-level ``user_rating`` is absent, non-int, or
        # below the gate is excluded entirely: one ``skipped (rating):``
        # stderr line, no synthesis or write (log/WAV/sidecar untouched),
        # no stdout block, no table row. ``--force`` never lifts this gate.
        if min_rating is not None:
            rating = _read_user_rating(sidecar)
            if rating is None or rating < min_rating:
                _live(f"skipped (rating): {name}")
                plans.append(
                    _Planned(
                        sample=sample_path,
                        name=name,
                        wav=wav,
                        log=log,
                        source_sha256="",  # never read: nothing processes
                        sidecar=sidecar,
                        rating_skipped=True,
                    )
                )
                continue
        source_sha256 = sha256_file(sample_path)
        cached: _CachedHit | None = None
        partial_result: SampleResult | None = None
        partial_missing: list[str] = []
        if not force:
            # Log hit first (a valid planned log wins the row source), then
            # the yaml sidecar hit — the log need not exist there.
            # Validation resume (plan T3, per-passage): a main-pass hit does
            # NOT imply a validation-pass hit — but only for samples whose
            # validation actually ran (the todo-7 trigger: PASS/REVIEW main
            # at level >= 1). A WARN/FAIL main writes no sections (nothing
            # ran), so its main hit alone resumes; re-gating it would
            # re-process it on every level >= 1 rerun. The decider returns
            # the MISSING passage ids (per-passage fp freshness): an empty
            # list routes to the existing full-hit arm (e.g. an L2-cached
            # log run at L1 — clara's fp matches, nothing missing), a
            # non-empty list builds a PARTIAL plan (main + present passages
            # hydrated from the log; the T4 drains synthesize only the
            # missing ones), and a corrupt body is a plain miss. The yaml
            # fallback below stays conservative: an absent/invalid log at
            # level >= 1 still misses there (validation state lives only
            # in logs).
            main_hit = _skip_hit(sample_path, log, name, fingerprint, source_sha256)
            headers = parse_log_headers(log, name) if main_hit else None
            if headers is not None:
                need_validation = high_validation >= 1 and headers["verdict"] in ("PASS", "REVIEW")
                missing_passages = (
                    validation_resume_hit(
                        log,
                        high_validation,
                        ("clara", "hard-stress"),
                        reference_text,
                        language,
                        model_size,
                        transcriber_name,
                        postproc=best_fast,
                    )
                    if need_validation
                    else []
                )
                body = parse_log_body(log)
                if body is not None and not missing_passages:
                    cached = _cached_hit(sample_path, name, log, wav, headers, body, language)
                    _live(f"skipped (cached): {name}")
                    _backfill_sidecar(
                        sidecar,
                        wav,
                        headers,
                        body,
                        source_sha256,
                        fingerprint,
                        language,
                        model_size,
                        transcriber_name,
                    )
                elif body is not None:
                    # Partial plan (plan T3): the main pass is cached but
                    # some required validation passages are missing/stale.
                    # Hydrate main + the fresh present passages through the
                    # SAME ``_cached_hit`` path a full hit uses (one parser,
                    # no duplication); ``cached`` stays None so the full-hit
                    # arms never fire on a partial. Consumption — synthesize
                    # only ``partial_missing`` — is the T4 drains' job.
                    hit = _cached_hit(sample_path, name, log, wav, headers, body, language)
                    assert missing_passages, "never emit an empty-missing partial plan"
                    partial_result = hit.result
                    # Drop the records of missing/stale passages: the T4
                    # drain re-runs exactly those and appends fresh records
                    # — a stale record here would duplicate the passage in
                    # the re-written log (the parser rejects duplicates).
                    stale = set(missing_passages)
                    partial_result.validation = [
                        record
                        for record in partial_result.validation
                        if record.passage not in stale
                    ]
                    partial_missing = missing_passages
                # else: the log changed under us — full re-process, never crash.
            else:
                # T5 sidecar-source rescue: the log is absent/invalid but a
                # matching sidecar qa block exists. Per-passage validation
                # freshness now reads the SIDECAR's validation entries (the
                # log-source decider above stays the log path's own gate);
                # a WARN/FAIL main never validated, so its main-only hit
                # still routes to the reduced-block full hit at any level.
                state = _yaml_hit(sample_path, fingerprint, source_sha256)
                if state is not None:
                    need_validation = high_validation >= 1 and state["verdict"] in (
                        "PASS",
                        "REVIEW",
                    )
                    missing_passages = (
                        _sidecar_validation_missing(
                            state,
                            high_validation,
                            reference_text,
                            language,
                            model_size,
                            transcriber_name,
                            postproc=best_fast,
                        )
                        if need_validation
                        else []
                    )
                    if missing_passages:
                        # Partial plan (T5): hydrate main + the present
                        # validation entries from the sidecar qa block;
                        # ``cached`` stays None so the full-hit arms never
                        # fire on a rescued partial. Consumption — synthesize
                        # only ``partial_missing`` onto the hydrated result,
                        # then the fresh write-log + re-inscribe sequence —
                        # is the T4 drains' job, shared with the log-source
                        # partials. No sidecar is created here: the rescue
                        # only reads a sidecar that already exists.
                        partial_result = _yaml_partial_hit(
                            sample_path,
                            name,
                            wav,
                            log,
                            language,
                            state,
                            reference_text,
                            model_size,
                            transcriber_name,
                        )
                        # Drop the records of missing/stale passages (the
                        # same T3 rule as the log-source partial): the drain
                        # re-runs exactly those and appends fresh records —
                        # a stale hydrated record would duplicate the passage
                        # in the re-written log (the parser rejects
                        # duplicated passages).
                        stale = set(missing_passages)
                        partial_result.validation = [
                            record
                            for record in partial_result.validation
                            if record.passage not in stale
                        ]
                        partial_missing = missing_passages
                    elif not need_validation:
                        # Level 0, or a WARN/FAIL main (validation never ran):
                        # the sidecar's main-pass facts cover the whole run —
                        # the existing REDUCED yaml-only hit, unchanged.
                        cached = _yaml_cached_hit(sample_path, name, wav, log, language, state)
                        _live(f"skipped (cached): {name}")
                    # else (PASS/REVIEW main with every required entry fresh
                    # but the log absent): the conservative pre-T5 miss — the
                    # reduced yaml block cannot carry a validated sample's
                    # worst-wins table row, so the sample re-processes fully;
                    # the fresh run rewrites the log, which then resumes
                    # normally.
        plans.append(
            _Planned(
                sample=sample_path,
                name=name,
                wav=wav,
                log=log,
                source_sha256=source_sha256,
                sidecar=sidecar,
                cached=cached,
                partial_result=partial_result,
                partial_missing=partial_missing,
            )
        )

    # T7 pre-run summary (plan §5): stderr at ALL levels including 0 (the §3
    # carve-out) — stdout stays results-only. Composition order (plan §7):
    # this block is FIRST after planning; T6's bar creation follows
    # immediately below.
    for line in _pre_summary(plans, high_validation, min_rating):
        _live(line)

    # Plan T6: the stderr progress bar. Total = fresh mains + partial-missing
    # passages (per-passage units computed in planning); fresh-sample
    # validation units are unknowable pre-run (validation triggers off main
    # verdicts) and are added dynamically when a main verdict triggers
    # validation. No work at all (everything cached / rating-skipped) means
    # no bar. A missing/broken tqdm yields None and every call site falls
    # back to the existing _live lines (never warn-and-skip). Composition
    # order (plan §7): T7's pre-summary block lands FIRST (before this
    # point), bar creation immediately AFTER it.
    fresh_mains = sum(
        1
        for planned in plans
        if not planned.rating_skipped and planned.cached is None and planned.partial_result is None
    )
    partial_units = sum(len(planned.partial_missing) for planned in plans)
    total_units = fresh_mains + partial_units
    bar = _progress_bar(total_units)

    def _progress_for(name: str, preplanned: int) -> ProgressFn:
        """A per-sample callback: ``preplanned`` units are budgeted (the
        planned total), any further unit is a fresh-sample validation unit
        that grows the bar's total dynamically (plan T6) before its update —
        the bar stays monotonic and ends at the true unit count."""
        budget = preplanned

        def cb(label: str) -> None:
            nonlocal budget
            if bar is None:
                return
            if budget <= 0:
                bar.total += 1
                bar.refresh()
            else:
                budget -= 1
            bar.set_postfix_str(f"{name} {label}")
            bar.update(1)

        return cb

    try:
        collected: list[SampleResult | None]
        if thread == 2:
            collected = _run_pipelined(
                plans,
                reference_text,
                language,
                transcriber,
                synthesize_for_sample,
                model_size,
                transcriber_name,
                emit,
                high_validation,
                _progress_for,
                best_fast=best_fast,
                print_chunks=print_chunks,
            )
        else:
            collected = []
            for planned in plans:
                if planned.rating_skipped:
                    collected.append(None)  # no result, no block, no table row
                    continue
                if planned.cached is not None:
                    result = planned.cached.result
                    # Full resume hit: no validation re-synthesis. ``_cached_hit``
                    # hydrated the records from the cached log's sections (todo 8
                    # seam, closed). The flag stays honest per sample: a WARN/FAIL
                    # main never validated (no sections exist), so only a
                    # PASS/REVIEW main (whose required sections were present)
                    # marks it; ``result.verdict`` is the log's main verdict via
                    # ``verdict_override``.
                    if high_validation >= 1 and result.verdict in ("PASS", "REVIEW"):
                        result.validated_from_cache = True
                elif planned.partial_result is not None:
                    # Partial plan (plan T4): the hydrated main is already final
                    # — no ``_run_one`` (the main passage is never
                    # re-synthesized). Synthesize ONLY ``partial_missing`` onto
                    # the hydrated result, then the same write-log + inscribe
                    # sequence a fresh run uses; the stdout block renders
                    # through the live-result path (``cached`` is None on a
                    # partial). ``validated_from_cache`` stays False — it marks
                    # full hits only.
                    result = planned.partial_result
                    _run_validation(
                        result,
                        language,
                        transcriber,
                        synthesize_for_sample,
                        high_validation,
                        only=planned.partial_missing,
                        progress=_progress_for(planned.name, len(planned.partial_missing)),
                        best_fast=best_fast,
                    )
                    _write_log(
                        result,
                        reference_text,
                        [],
                        source_sha256=planned.source_sha256,
                        high_validation=high_validation,
                        postproc=best_fast,
                    )
                    _inscribe_sidecar(planned, result, reference_text, high_validation, best_fast)
                else:
                    result = _run_one(
                        planned,
                        reference_text,
                        language,
                        transcriber,
                        synthesize_for_sample,
                        model_size,
                        transcriber_name,
                        high_validation,
                        _progress_for(planned.name, 1),
                        best_fast=best_fast,
                        print_chunks=print_chunks,
                    )
                    # Inscribe before the next sample starts synthesizing: an
                    # interrupt or crash on a later sample keeps this sidecar.
                    _inscribe_sidecar(planned, result, reference_text, high_validation, best_fast)
                collected.append(result)
                emit(_cached_block(planned, result))
        # Rating-skipped slots stay None: excluded from the returned results,
        # the stdout blocks, and the ranking table; their files on disk are
        # never written or backfilled.
        results = [result for result in collected if result is not None]
        # Skipped rows feed the table as re-parsed header rows (never re-derived
        # verdicts); fresh rows their live results.
        table_rows: list[SampleResult | _ParsedRow] = [
            planned.cached.row if planned.cached is not None else result
            for planned, result in zip(plans, collected)
            if result is not None
        ]
        if len(samples) == 1:
            # Single-sample run: quiet prints only the score line; a
            # rating-skipped lone sample has none, so stdout stays empty.
            if results and quiet:
                print(_score_line(results[0]), flush=True)
        else:
            if not quiet:
                print(flush=True)  # one blank line between blocks and the table
            print(_ranking_table(table_rows), flush=True)
        # T7 end summary (plan §5): stderr after the stdout table — averages
        # over fresh work only (cached timings are zeroed in-memory and
        # excluded by plan kind; partials contribute only their drained
        # passages), then the processed/cached/skipped totals.
        for line in _end_summary(plans, collected, min_rating):
            _live(line)
        return results
    finally:
        if bar is not None:
            bar.close()
