"""Parallel (spawn process pool) batch executor: ordered ``list[Run]`` -> audio.

EXPERIMENTAL — the audio source for the CLI's ``--parallel`` path (wired by
``cli.py``, T4); both the ``--output`` WAV and ``--pcm-out`` sinks consume the
same ordered emitter. The sequential executor (``tts_run.py``) is untouched.
Consumes the runs produced by ``preprocessing.build_runs`` and yields the
audio in stream order as 1-D float32 numpy arrays at 24 kHz. Every run except
the head is yielded as ONE array (sinks write whole runs; chunk boundaries
inside those runs are not observable); the HEAD run — the first audio run —
streams CHUNK-BY-CHUNK exactly like ``tts_run.py``, so parallel TTFB equals
the head run's first chunk, not its whole synthesis.

Architecture (plan pocket-tts-parallel-chunks D4/D9/D10/D11):

- The parent classifies runs first. ``"pause"`` runs (``np.zeros(ms * 24)``),
  empty / whitespace-only runs, and no-usable-state runs (``state`` or
  ``language`` ``None`` -> ERROR log) are handled INLINE — mirroring
  ``tts_run.py:105-130`` — and are never scheduled to the pool. Audio runs
  become ``_Job`` payloads ``(run_index, text, state, language)``.
- ``OMP/MKL/OPENBLAS_NUM_THREADS=1`` are pinned in ``os.environ`` at module
  import, BEFORE any pool creation (spawn children inherit them and import
  torch fresh, so the caps bind in every worker even when the parent already
  imported torch). Each pool worker pins ``torch.set_num_threads(1)`` plus
  (best-effort) ``set_num_interop_threads(1)`` — interop can only be set once
  per process — and builds a FRESH ``ModelCache`` from ``cache_kwargs`` (the
  parent cache holds a ``threading.Lock`` and is never pickled or shared),
  pre-warming the batch's languages sequentially (HF hub filelocks serialize
  cross-worker fetches).
- Jobs 1..K are dispatched to the pool BEFORE the parent generates the first
  chunk of the head run (run 0), so worker model loads overlap the TTFB
  fast-path: the head run is streamed from a parent-side chunk iterator that
  the emitter pulls from lazily, only once it reaches the head run's index
  (the parent pins one torch thread too — it must not compete with the W
  workers for cores). The head's ``ModelCache`` is the caller's
  ``head_model_cache`` when provided (already warm from ``build_runs`` — no
  fresh cache build, no model load); when ``None``, a fresh parent cache is
  built from ``cache_kwargs`` (the original behavior).
- Scheduling (D4, locked math): ``c_i = 1.0*len(text_i) + 400*voice_miss +
  2000*lang_miss``; ``c`` is min-max normalized over the batch; priority
  ``p_i = 0.7*pos_norm + 0.3*cost_norm``, dispatched ascending. voice/lang
  misses are approximated deterministically (the plan permits this): the
  FIRST occurrence of a ``(voice_id, style, language)`` triple costs
  ``voice_miss`` and the FIRST occurrence of a language costs ``lang_miss``;
  every later repeat is treated as a resolution-cache hit (miss = 0).
  In-flight jobs are bounded by ``window`` (>= 1); anti-starvation boosts
  the lowest unemitted job to dispatch next once it has been blocking
  emission for more than 500 ms.
- Completed futures land in a reorder buffer ``{run_index: audio}`` for all
  runs EXCEPT the head (which streams directly); the emitter yields the
  longest in-order prefix and fires ``on_run_done(index,
  total_samples)`` in index order right after each run's audio — the same
  contract as ``tts_run.py:69-81`` (callback failure logged, never raised).
- Pool lifecycle (FIX C): ``create_parallel_pool`` builds + pre-warms the
  spawn pool EARLY so worker boot overlaps the caller's ``build_runs`` work;
  ``tts_run_parallel(pool=...)`` uses it instead of creating one. A provided
  pool is CONSUMED by the executor: it is closed at normal end — or on the
  first pool loss, after which an internally rebuilt pool (closed at the
  end) takes over — so the caller must not reuse the pool object afterwards
  (its own later close is an idempotent no-op). Without ``pool=`` the
  executor creates, owns and closes its pool as before.
- Determinism (D11): when ``seed`` is given, run ``i`` is generated under
  ``torch.manual_seed(seed + i)`` (``i`` = the run's index in ``runs``), so
  two parallel invocations with the same seed + batch produce identical
  output. Parallel-vs-sequential byte-identity is NOT claimed (different
  RNG streams by design).
- Error contract (D10): a worker-side model LOAD failure
  (``ModelLoadError``) aborts the whole batch — the error propagates to the
  caller exactly like the sequential CLI path — while a per-run GENERATION
  error is logged as ERROR and that run is skipped as silence (G8). On the
  head run the same rule applies per-chunk: chunks yielded before the error
  stay emitted (the sink already consumed them), nothing further is
  generated, and ``on_run_done`` reports the samples emitted so far. A run
  still unfinished ``timeout_s`` (default 120) after dispatch means its
  worker is wedged: the executor kills the pool's processes (a plain
  ``as_completed(timeout)`` cannot cancel a running future, and a hung
  worker would block interpreter exit via the atexit join), rebuilds the
  pool and re-dispatches unfinished runs. Worker death (OOM kill) surfaces
  as ``BrokenProcessPool`` (caught via its ``BrokenExecutor`` base): same
  rebuild + re-dispatch path. Every run in flight during a pool loss is
  marked as a loss; a run with ``_MAX_LOSSES`` losses is given up as
  silence — so a run that repeatedly kills/wedges its worker can never loop
  (T1 gotcha: do not re-dispatch a crashing task forever). After a loss the
  surviving suspects are re-dispatched ONE AT A TIME, so a poison run
  cannot take innocent co-fliers down with it. The generator therefore
  never hangs.

Test fault hook (QA / tests only): set ``FAULT_ENV`` to ``"crash@<i>"``
(worker ``os._exit(1)`` on run ``i`` -> BrokenProcessPool), ``"hang@<i>"``
(worker sleeps ~1h on run ``i`` -> timeout path) or ``"generror@<i>"``
(run ``i`` fails generation) before dispatch.

Import-light: no pocket-tts/torch import at module import time; the worker
initializer and the run-0 fast-path import torch lazily, like ``tts_run.py``.
"""

# allow: SIZE_OK — one cohesive executor state machine (classification,
# scheduler, reorder buffer and pool lifecycle share mutable state; splitting
# it would split the state across modules in the same file-count budget).

from __future__ import annotations

import logging
import multiprocessing
import os
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, BrokenExecutor, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from typing import Any

import numpy as np

from .model_cache import ModelCache, ModelLoadError
from .paths import DEFAULT_SINK_RATE
from .state import Run
from .tts_run import DEFAULT_FRAMES_AFTER_EOS, MAX_TOKEN_PER_CHUNK, _notify_run_done

__all__ = ["FAULT_ENV", "create_parallel_pool", "tts_run_parallel"]

logger = logging.getLogger(__name__)

# D9: pin BLAS/OpenMP thread counts BEFORE any pool creation — spawn children
# inherit os.environ and import torch fresh, so the caps bind in every worker
# even when the parent imported torch before this module.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = "1"

#: Mimi decodes at a fixed 24 kHz (same boundary as ``tts_run.py``).
_SAMPLES_PER_MS = DEFAULT_SINK_RATE // 1000  # 24

#: Anti-starvation (D4): boost the lowest unemitted job after this much blocking.
_HEAD_BOOST_S = 0.5

#: Pool-loss events a single run may survive before it is given up as silence
#: (initial dispatch + one retry). A run in flight during two losses is
#: treated as the task that itself breaks/wedges the pool (T1 gotcha).
_MAX_LOSSES = 2

#: Test fault hook env var (see the module docstring); QA/tests only.
FAULT_ENV = "_TTS_PARALLEL_TEST_FAULT"


@dataclass(frozen=True, slots=True)
class _Job:
    """One dispatchable audio run; pickles across the spawn boundary."""

    run_index: int
    text: str
    state: Any
    language: str
    priority: float
    seed: int | None


def _generate_audio(
    model: Any, job: _Job, frames_after_eos: int | None, max_tokens: int
) -> np.ndarray:
    """Run the pocket-tts stream for ``job`` and concatenate to one float32 array.

    ``job.text`` is passed through UNMODIFIED (G5: ``build_runs`` already
    padded it). ``copy_state=True`` on every call so cached states are never
    mutated (R9). Non-numpy chunks are converted the safe way (CUDA-safe
    ``detach().cpu().numpy()``, same as ``tts_run.py``).
    """
    chunks = [
        chunk if isinstance(chunk, np.ndarray) else chunk.detach().cpu().numpy()
        for chunk in model.generate_audio_stream(
            model_state=job.state,
            text_to_generate=job.text,
            frames_after_eos=frames_after_eos,
            max_tokens=max_tokens,
            copy_state=True,
        )
    ]
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def _head_chunks(
    job: _Job,
    cache_kwargs: dict[str, Any],
    head_model_cache: ModelCache | None,
    frames_after_eos: int | None,
    max_tokens: int,
) -> Iterator[np.ndarray]:
    """Run-0 TTFB fast-path: stream the first audio run CHUNK-BY-CHUNK in the parent.

    The emitter pulls from this iterator lazily — only once it reaches the
    head run's index — so the pool jobs 1..K are dispatched before the first
    chunk is generated (D4: dispatch-before-run0). ``head_model_cache``, when
    given, is the caller's already-warm cache (FIX A: no fresh ``ModelCache``
    build, no model load here); when ``None`` a fresh parent ``ModelCache``
    is built from ``cache_kwargs`` (same generation kwargs as the workers).
    ``ModelLoadError`` propagates: the batch aborts exactly like the
    sequential executor (D10). A generation failure is the G8 contract per
    chunk: chunks already yielded stay emitted, nothing further is generated,
    and the emitter's ``on_run_done(head, emitted)`` fires with the samples
    emitted so far (0 when the very first chunk failed).
    """
    model_cache = head_model_cache if head_model_cache is not None else ModelCache(**cache_kwargs)
    # ``ModelCache.get`` returns ``object | None``; the duck-typed model surface
    # is Any here (same boundary widening as tts_run.py).
    model: Any = model_cache.get(job.language)
    if model is None:
        logger.error(
            "run %d has no model for language %r; skipped as silence", job.run_index, job.language
        )
        return
    import torch

    torch.set_num_threads(1)  # the parent must not compete with the W workers
    if job.seed is not None:
        torch.manual_seed(job.seed)  # D11: set before the head run's FIRST chunk
    try:
        for chunk in model.generate_audio_stream(
            model_state=job.state,
            text_to_generate=job.text,
            frames_after_eos=frames_after_eos,
            max_tokens=max_tokens,
            copy_state=True,
        ):
            yield chunk if isinstance(chunk, np.ndarray) else chunk.detach().cpu().numpy()
    except Exception as exc:  # noqa: BLE001 - G8: same skip-as-silence contract as a worker run
        logger.error(
            "run %d generation failed in parent; skipped as silence: %s", job.run_index, exc
        )


def _priorities(raw: list[tuple[int, str, Any, str, str | None, str | None]]) -> dict[int, float]:
    """D4 priority per audio run: ``p = 0.7*pos_norm + 0.3*cost_norm``.

    ``cost = 1.0*len(text) + 400*voice_miss + 2000*lang_miss`` (chars ~ ms
    scale; a voice miss ~ sidecar encode; a language miss ~ model load),
    min-max normalized over the batch. Misses are first-occurrence only (see
    the module docstring): deterministic and simple.
    """
    costs: dict[int, float] = {}
    seen_langs: set[str] = set()
    seen_voices: set[tuple[str | None, str | None, str]] = set()
    for run_index, text, _state, language, voice_id, style in raw:
        lang_miss = language not in seen_langs
        seen_langs.add(language)
        voice_miss = (voice_id, style, language) not in seen_voices
        seen_voices.add((voice_id, style, language))
        costs[run_index] = 1.0 * len(text) + 400.0 * voice_miss + 2000.0 * lang_miss
    low, high = min(costs.values()), max(costs.values())
    span = high - low
    n = len(raw)
    return {
        run_index: 0.7 * (pos / (n - 1) if n > 1 else 0.0)
        + 0.3 * ((costs[run_index] - low) / span if span else 0.0)
        for pos, (run_index, *_rest) in enumerate(raw)
    }


def _spawn_pool(initargs: tuple[Any, ...], workers: int) -> ProcessPoolExecutor:
    """Create the spawn-context pool (D2: spawn ONLY, never fork).

    Processes are created lazily on first submit, so a batch with no pool
    jobs never spawns one. ``initargs`` carries everything a worker needs:
    the fresh-cache kwargs, the languages to pre-warm (D9) and the per-call
    generation flags (never silently dropped).
    """
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_worker_init,
        initargs=initargs,
    )


def _close_pool(pool: ProcessPoolExecutor) -> None:
    """Kill the worker processes, then shut down without waiting (F3/D10).

    ``ProcessPoolExecutor.shutdown`` never terminates running workers, so a
    wedged worker would block interpreter exit via the atexit join; killing
    the processes first is the only reliable terminate path. Anything the
    pool still holds is either resolved or deliberately abandoned.
    """
    for process in list((getattr(pool, "_processes", None) or {}).values()):
        process.kill()
    pool.shutdown(wait=False, cancel_futures=True)


def create_parallel_pool(
    cache_kwargs: dict[str, Any],
    preload_languages: Sequence[str],
    workers: int,
    frames_after_eos: int | None = DEFAULT_FRAMES_AFTER_EOS,
    max_tokens: int = MAX_TOKEN_PER_CHUNK,
) -> ProcessPoolExecutor:
    """Create + pre-warm the spawn pool EARLY (FIX C).

    Lets a caller start worker boot (spawn + torch import + language
    pre-warm, ~4.5 s/worker cold) BEFORE its own ``build_runs`` work, so the
    two overlap; hand the result to ``tts_run_parallel(pool=...)``. Uses the
    same spawn context, initializer and initargs the executor's own pool
    would use — ``preload_languages`` should be the batch's non-head model
    languages (D9; pre-warm failures never break the pool — the real load
    error surfaces on the job and aborts the batch, D10). Ownership: the
    pool is CONSUMED by ``tts_run_parallel`` (see its docstring).
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    initargs = (cache_kwargs, tuple(preload_languages), frames_after_eos, max_tokens)
    return _spawn_pool(initargs, workers)


_WORKER_CACHE: ModelCache | None = None
_WORKER_FRAMES_AFTER_EOS: int | None = None
_WORKER_MAX_TOKENS: int = MAX_TOKEN_PER_CHUNK


def _worker_init(
    cache_kwargs: dict[str, Any],
    preload: tuple[str, ...],
    frames_after_eos: int | None,
    max_tokens: int,
) -> None:
    """Worker initializer (D9): pin threads, fresh cache, pre-warm languages."""
    global _WORKER_CACHE, _WORKER_FRAMES_AFTER_EOS, _WORKER_MAX_TOKENS
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)  # can only be set once per process
    except RuntimeError:
        pass
    cache = ModelCache(**cache_kwargs)
    _WORKER_CACHE = cache
    _WORKER_FRAMES_AFTER_EOS = frames_after_eos
    _WORKER_MAX_TOKENS = max_tokens
    # Pre-warm sequentially (D9: hub filelocks serialize cross-worker fetches).
    # A warm-up failure must not break the pool; the real load error surfaces
    # on the job call and aborts the batch (D10).
    for language in preload:
        try:
            cache.get(language)
        except Exception as exc:  # noqa: BLE001 - warm-up must not kill the worker
            logger.warning("worker pre-warm of %r failed: %s", language, exc)


def _worker_synthesize(job: _Job) -> tuple[str, Any]:
    """Generate one run in a worker: ("ok", audio) or ("gen_error", reason).

    A ``ModelLoadError`` (worker-side model LOAD failure) is never caught
    here: it propagates so the parent aborts the whole batch (D10).
    """
    kind, _, target = os.environ.get(FAULT_ENV, "").partition("@")
    if target == str(job.run_index):
        if kind == "crash":
            os._exit(1)
        if kind == "hang":
            time.sleep(3600.0)
        if kind == "generror":
            return ("gen_error", f"forced generation failure for run {job.run_index}")
    assert _WORKER_CACHE is not None  # the initializer runs before any task
    import torch

    if job.seed is not None:
        torch.manual_seed(job.seed)  # D11: per-run deterministic RNG stream
    model = _WORKER_CACHE.get(job.language)
    if model is None:
        return ("gen_error", f"no model for language {job.language!r}")
    try:
        return ("ok", _generate_audio(model, job, _WORKER_FRAMES_AFTER_EOS, _WORKER_MAX_TOKENS))
    except Exception as exc:  # noqa: BLE001 - G8: per-run generation failure -> silence
        return ("gen_error", f"{type(exc).__name__}: {exc}")


def tts_run_parallel(
    runs: list[Run],
    cache_kwargs: dict[str, Any],
    *,
    workers: int,
    window: int,
    timeout_s: float = 120,
    seed: int | None = None,
    on_run_done: Callable[[int, int], None] | None = None,
    frames_after_eos: int | None = DEFAULT_FRAMES_AFTER_EOS,
    max_tokens: int = MAX_TOKEN_PER_CHUNK,
    head_model_cache: ModelCache | None = None,
    pool: ProcessPoolExecutor | None = None,
) -> Iterator[np.ndarray]:
    """Yield the audio for ``runs`` in stream order (see the module docstring).

    ``cache_kwargs`` constructs every ``ModelCache`` built here (per-worker and,
    absent ``head_model_cache``, the parent head fast-path) — generation flags
    (``temp``, ``sampler_decode_steps``, ``noise_clamp``, ``eos_threshold``,
    ``quantize``) ride through it and are never silently dropped;
    ``frames_after_eos``/``max_tokens`` are forwarded to every worker call.
    ``workers`` is the pool size, ``window`` the bounded in-flight job count
    (K >= 1), ``timeout_s`` the per-run wall-clock budget before the pool is
    killed and rebuilt (D10).

    ``head_model_cache`` (FIX A): the caller's already-warm ``ModelCache`` for
    the head fast-path — used as-is (no fresh build, no model load; the CLI's
    cache is warm from ``build_runs``). ``None`` keeps the original behavior
    (a fresh parent cache built from ``cache_kwargs``).

    ``pool`` (FIX C): a pool from ``create_parallel_pool`` to use instead of
    creating one here (worker boot then overlaps the caller's ``build_runs``).
    Ownership (documented contract): the executor CONSUMES whatever pool it
    runs on — a provided pool is closed at normal end, or on the first pool
    loss (after which the executor rebuilds internally, owns the rebuilt pool
    and closes it at the end). The caller must therefore not reuse the pool
    object after ``tts_run_parallel`` finishes; closing it again is an
    idempotent no-op. ``None`` (default) keeps the original create+own+close
    behavior. See the module docstring for the scheduling, determinism and
    error contracts.
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    # 1) Classify: inline silence events (tts_run.py:105-130 semantics) vs jobs.
    inline: dict[int, np.ndarray | None] = {}
    raw: list[tuple[int, str, Any, str, str | None, str | None]] = []
    for index, run in enumerate(runs):
        if run.kind == "pause":
            # Same silence semantics as tts_run.py:105-112; a pause can never
            # trigger a model load, so it is never scheduled.
            inline[index] = (
                np.zeros(run.ms * _SAMPLES_PER_MS, dtype=np.float32) if run.ms is not None else None
            )
        elif not run.text.strip():  # G9 (defense in depth)
            inline[index] = None
        elif run.state is None or run.language is None:  # no usable state
            logger.error(
                "run %d has no usable model state (language=%r); skipped as silence",
                index,
                run.language,
            )
            inline[index] = None
        else:
            raw.append((index, run.text, run.state, run.language, run.voice_id, run.style))

    priorities = _priorities(raw)
    jobs = {
        run_index: _Job(
            run_index,
            text,
            state,
            language,
            priorities[run_index],
            seed + run_index if seed is not None else None,
        )
        for run_index, text, state, language, _voice, _style in raw
    }
    head = raw[0][0] if raw else -1
    window_k = max(1, window)
    preload = tuple(dict.fromkeys(j.language for j in jobs.values() if j.run_index != head))

    losses: dict[int, int] = {}  # run_index -> pool-loss events survived
    attempts: dict[int, int] = {}  # run_index -> total dispatch attempts
    in_flight: dict[int, Future[tuple[str, Any]]] = {}
    dispatched_at: dict[int, float] = {}
    fut_owner: dict[Future[tuple[str, Any]], int] = {}
    reorder: dict[int, np.ndarray | None] = {}
    pending: list[int] = sorted((i for i in jobs if i != head), key=lambda i: (priorities[i], i))
    head_wait: tuple[int, float] | None = None  # (run_index, since) — anti-starvation

    initargs: tuple[Any, ...] = (cache_kwargs, preload, frames_after_eos, max_tokens)
    # FIX C: a caller-provided pool is used as-is and consumed (closed at
    # normal end or on the first pool loss); otherwise create unconditionally —
    # an executor with no submits spawns no processes, and the non-Optional
    # ``live_pool`` keeps the dispatch closures type-clean.
    live_pool: ProcessPoolExecutor = pool if pool is not None else _spawn_pool(initargs, workers)

    def _dispatch(run_index: int) -> None:
        nonlocal head_wait
        attempts[run_index] = attempts.get(run_index, 0) + 1
        fut = live_pool.submit(_worker_synthesize, jobs[run_index])
        in_flight[run_index] = fut
        fut_owner[fut] = run_index
        dispatched_at[run_index] = time.monotonic()
        if head_wait is not None and head_wait[0] == run_index:
            head_wait = None

    def _pick_next() -> int | None:
        """Next dispatch: boosted head after _HEAD_BOOST_S, else priority order."""
        if not pending:
            return None
        if (
            head_wait is not None
            and head_wait[0] in pending
            and time.monotonic() - head_wait[1] > _HEAD_BOOST_S
        ):
            pending.remove(head_wait[0])
            return head_wait[0]
        return pending.pop(0)

    def _refill() -> None:
        """Keep the bounded in-flight window full (D4); suspects dispatch alone."""
        while pending and len(in_flight) < window_k:
            run_index = _pick_next()
            if run_index is None:
                return
            if run_index in losses and in_flight:
                pending.insert(0, run_index)  # wait for the pool to drain first
                return
            _dispatch(run_index)

    def _pool_lost() -> None:
        """Worker death or timeout kill: rebuild the pool + re-dispatch (D10).

        Every run that was in flight is marked as a loss; a run with
        ``_MAX_LOSSES`` losses is given up as silence (never re-dispatched
        again).         Survivors re-queue in priority order; the refill then
        dispatches suspects one at a time (poison-run isolation).
        """
        nonlocal live_pool
        failed = list(in_flight)
        in_flight.clear()
        dispatched_at.clear()
        fut_owner.clear()
        _close_pool(live_pool)
        redo: list[int] = []
        for run_index in failed:
            losses[run_index] = losses.get(run_index, 0) + 1
            if losses[run_index] >= _MAX_LOSSES:
                logger.error(
                    "run %d failed in %d pool attempts (worker death/timeout); skipped as silence",
                    run_index,
                    _MAX_LOSSES,
                )
                reorder[run_index] = None
            else:
                redo.append(run_index)
        pending[:] = sorted(set(pending) | set(redo), key=lambda i: (priorities[i], i))
        live_pool = _spawn_pool(initargs, workers)

    def _await_progress() -> None:
        """Wait for the next completion; kill + rebuild on timeout (D10/F3)."""
        nonlocal head_wait
        _refill()
        assert in_flight, "an unresolved run is always pending or in flight"
        if next_emit in pending and (head_wait is None or head_wait[0] != next_emit):
            head_wait = (next_emit, time.monotonic())
        deadline = min(dispatched_at[i] + timeout_s for i in in_flight)
        done, _not_done = wait(
            list(in_flight.values()),
            timeout=max(0.0, deadline - time.monotonic()),
            return_when=FIRST_COMPLETED,
        )
        if not done:
            logger.warning(
                "parallel pool timed out after %.1fs; killing workers and rebuilding for %d run(s)",
                timeout_s,
                len(in_flight),
            )
            _pool_lost()
            return
        broke = False
        for fut in done:
            run_index = fut_owner[fut]
            try:
                status, payload = fut.result()
            except (BrokenExecutor, BrokenProcessPool):
                broke = True  # stay in in_flight; _pool_lost re-dispatches everything
                continue
            except ModelLoadError:
                raise  # D10: worker-side model LOAD failure aborts the whole batch
            fut_owner.pop(fut)
            del in_flight[run_index]
            del dispatched_at[run_index]
            if status == "ok":
                reorder[run_index] = payload
            else:
                logger.error(
                    "run %d generation failed in worker; skipped as silence: %s", run_index, payload
                )
                reorder[run_index] = None
        if broke:
            logger.warning(
                "worker died with %d run(s) in flight; rebuilding pool and re-dispatching",
                len(in_flight),
            )
            _pool_lost()

    try:
        if jobs:
            # D4: dispatch jobs 1..K BEFORE the parent generates the head's
            # first chunk so the workers' warm model loads overlap the TTFB
            # fast-path (the head iterator itself is created lazily below).
            _refill()

        head_chunks: Iterator[np.ndarray] | None = None  # FIX B: created lazily
        head_emitted = 0
        next_emit = 0
        while next_emit < len(runs):
            if next_emit == head:  # head == -1 (no audio jobs) never matches
                if head_chunks is None:
                    head_chunks = _head_chunks(
                        jobs[head], cache_kwargs, head_model_cache, frames_after_eos, max_tokens
                    )
                try:
                    chunk = next(head_chunks)
                except StopIteration:
                    _notify_run_done(on_run_done, next_emit, head_emitted)
                    next_emit += 1
                    continue
                head_emitted += chunk.size
                yield chunk  # chunk-by-chunk, exactly like sequential tts_run
                continue
            if next_emit in inline:
                audio = inline.pop(next_emit)
                if audio is not None:
                    yield audio
                    _notify_run_done(on_run_done, next_emit, audio.size)
                else:
                    _notify_run_done(on_run_done, next_emit, 0)
                next_emit += 1
                continue
            if next_emit not in reorder:
                _await_progress()
                continue
            audio = reorder.pop(next_emit)
            if audio is not None and audio.size:
                yield audio
                _notify_run_done(on_run_done, next_emit, audio.size)
            else:
                _notify_run_done(on_run_done, next_emit, 0)
            next_emit += 1
    finally:
        _close_pool(live_pool)
