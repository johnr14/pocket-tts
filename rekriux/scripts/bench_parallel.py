"""Parallel-chunks spike harness (plan T1 — experimental, not part of the package).

Measures the sequential baseline and runs the Phase-0 backend probes for the
`exp/parallel-chunks` plan: spawn vs threads, run.state picklability, a
fresh-per-worker ModelCache, per-model peak RSS, and a BrokenProcessPool
recovery probe. Read-only with respect to the product code.

Usage:
  uv run python scripts/bench_parallel.py --mode sequential --text-file chunking_test.txt
  uv run python scripts/bench_parallel.py --mode spike --text-file chunking_test.txt --max-chars 40
  uv run python scripts/bench_parallel.py --mode rss --langs en,fr
  uv run python scripts/bench_parallel.py --mode rss-one --lang french_24l  # internal
  uv run python scripts/bench_parallel.py --mode parallel --text-file chunking_test.txt \
      --lang fr --parallel 2 --seed 42   # product executor (tts_run_parallel)

Thread limits (OMP/MKL/OPENBLAS) are pinned to 1 BEFORE anything imports torch;
per-worker torch threading is additionally set with torch.set_num_threads(1).
RSS is stdlib-only: resource.getrusage + /proc/self/status VmHWM (no psutil).
"""

# allow: SIZE_OK — one-off measurement harness (plans T1/T6), five modes in one
# script (sequential baseline / spawn-vs-threads spike / per-model RSS driver /
# RSS worker subprocess / product-executor acceptance bench). Measurement
# artifact, not long-lived product code.

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import pickle
import resource
import subprocess
import sys
import threading
import time
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pocket_tts_stream.model_cache import ModelCache
    from pocket_tts_stream.state import Run

# D7/4: pin BLAS/OpenMP thread counts BEFORE any torch import anywhere in
# this process tree (module import time is early enough: pocket_tts_stream
# itself is import-light and pulls torch only lazily).
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ---------------------------------------------------------------------------
# RSS helpers (stdlib only)
# ---------------------------------------------------------------------------


def vmhwm_kb() -> int:
    """Peak resident set (VmHWM) from /proc/self/status in kB; 0 if unreadable."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def peak_rss_kb() -> int:
    """getrusage max RSS in kB (Linux unit), cross-checked against VmHWM."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # kB on Linux
    return max(ru, vmhwm_kb())


def _sample_children(
    peaks: dict[int, int], cpu_ticks: dict[int, int], stop: threading.Event
) -> None:
    """Track each direct child process's VmHWM + cumulative CPU time until `stop`.

    Spawn-pool workers are direct children (PPid == this pid); VmHWM in
    /proc/<pid>/status is a high-water mark, so a periodic scan (0.5 s)
    captures each worker's true peak without psutil. Dead entries vanish
    from /proc and are simply skipped. CPU ticks come from
    /proc/<pid>/stat (utime+stime, CLK_TCK units; parse after the comm's
    closing paren — comm may contain spaces).
    """
    proc = Path("/proc")
    me = os.getpid()
    while not stop.is_set():
        for status in proc.glob("[0-9]*/status"):
            try:
                lines = status.read_text().splitlines()
            except OSError:
                continue
            ppid = hwm = None
            for line in lines:
                if line.startswith("PPid:"):
                    ppid = int(line.split()[1])
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1])
            if ppid == me and hwm is not None:
                pid = int(status.parent.name)
                if hwm > peaks.get(pid, 0):
                    peaks[pid] = hwm
                try:
                    fields = (proc / f"{pid}/stat").read_text().rpartition(")")[2].split()
                    if len(fields) >= 13:  # utime/stime are stat fields 14/15
                        cpu_ticks[pid] = int(fields[11]) + int(fields[12])
                except (OSError, ValueError, IndexError):
                    continue
        stop.wait(0.5)


# ---------------------------------------------------------------------------
# Model cache / runs plumbing
# ---------------------------------------------------------------------------


def make_cache(args) -> ModelCache:
    from pocket_tts_stream.model_cache import ModelCache

    return ModelCache(
        max_models=4,
        idle_time=300.0,
        temp=args.temperature,
        sampler_decode_steps=args.sampler_decode_steps,
        noise_clamp=args.noise_clamp,
        eos_threshold=args.eos_threshold,
    )


def build_runs_for(args, text: str, lang: str):
    """Preload the model for `lang`, then build the runs (mirrors the CLI order)."""
    from pocket_tts_stream import paths
    from pocket_tts_stream.state import VoicePackIndex
    from preprocessing.pipeline import build_runs

    cache = make_cache(args)
    t0 = time.perf_counter()
    cache.get(lang)  # force the model load outside the timed synthesis window
    load_s = time.perf_counter() - t0
    index = VoicePackIndex(Path(args.voices_dir) if args.voices_dir else paths.VOICES_ROOT)
    index.scan()
    runs = build_runs(
        text, args.voice, None, lang, args.voices_dir, False, cache, index, max_chars=args.max_chars
    )
    return cache, runs, load_s


def stream_runs(runs, cache):
    """Consume tts_run; return (wall_s, ttfb_s, samples_per_run, total_samples)."""
    from pocket_tts_stream.tts_run import tts_run

    samples: dict[int, int] = {}
    t0 = time.perf_counter()
    ttfb = None
    total = 0

    def on_done(index: int, n: int) -> None:
        samples[index] = n

    for chunk in tts_run(runs, cache, on_run_done=on_done):
        if ttfb is None:
            ttfb = time.perf_counter() - t0
        total += chunk.size
    wall = time.perf_counter() - t0
    return wall, ttfb, samples, total


def synth_one_state(model, state, text: str) -> int:
    """Synthesize `text` from `state` directly; return emitted sample count."""
    import numpy as np

    total = 0
    for chunk in model.generate_audio_stream(
        model_state=state,
        text_to_generate="  " + text + "  ",
        frames_after_eos=None,
        max_tokens=50,
        copy_state=True,
    ):
        if not isinstance(chunk, np.ndarray):
            chunk = chunk.detach().cpu().numpy()
        total += chunk.size
    return total


# ---------------------------------------------------------------------------
# Worker side (spawn pool). Runs in a fresh interpreter: no parent ModelCache
# ever crosses the boundary — a fresh per-worker cache is built from kwargs.
# ---------------------------------------------------------------------------

_WORKER_KWARGS: dict | None = None
_WORKER_CACHE = None


def _worker_init(temperature, sampler_decode_steps, noise_clamp, eos_threshold, preload_lang):
    global _WORKER_KWARGS, _WORKER_CACHE
    import torch

    torch.set_num_threads(1)
    from pocket_tts_stream.model_cache import ModelCache

    _WORKER_KWARGS = {
        "temp": temperature,
        "sampler_decode_steps": sampler_decode_steps,
        "noise_clamp": noise_clamp,
        "eos_threshold": eos_threshold,
    }
    t0 = time.perf_counter()
    _WORKER_CACHE = ModelCache(**_WORKER_KWARGS)
    if preload_lang:
        _WORKER_CACHE.get(preload_lang)  # keep model load out of the timed window
    print(
        f"[worker pid={os.getpid()}] init ok preload={preload_lang!r} "
        f"init_s={time.perf_counter() - t0:.1f} vmhwm_kb={vmhwm_kb()}",
        flush=True,
    )


def _worker_synthesize(runs):
    """Synthesize a batch of runs with the worker-local cache; return metrics."""
    t0 = time.perf_counter()
    ttfb = None
    total = 0
    for chunk in tts_run_import()(runs, _WORKER_CACHE):
        if ttfb is None:
            ttfb = time.perf_counter() - t0
        total += chunk.size
    return {
        "pid": os.getpid(),
        "wall_s": time.perf_counter() - t0,
        "ttfb_s": ttfb,
        "total_samples": total,
        "vmhwm_kb": vmhwm_kb(),
        "n_runs": len(runs),
    }


def tts_run_import() -> Any:
    from pocket_tts_stream.tts_run import tts_run

    return tts_run


def _worker_maybe_crash(tag: str) -> str:
    """BrokenProcessPool probe: hard-exit when tagged, else echo after a delay.

    The delay keeps the survivor tasks in flight long enough for the crash
    to land while they are pending — the point of the probe.
    """
    if tag == "CRASHNOW":
        print(f"[worker pid={os.getpid()}] os._exit(1)", flush=True)
        os._exit(1)
    time.sleep(0.5)
    return f"ok:{tag}"


def _boot_probe() -> None:
    """Trivial force-boot task: ProcessPoolExecutor spawns lazily on submit."""


def _instrument_submit(pool: ProcessPoolExecutor, events: list[tuple[str, float, int]]) -> None:
    """Wrap ``pool.submit`` to record per-run dispatch/complete times (bench-only).

    Instance-level shadowing: the pool object stays a genuine
    ``ProcessPoolExecutor`` for the executor's consume contract; everything
    else (kill/shutdown in ``_close_pool``) is untouched.
    """
    real_submit = pool.submit

    def timed_submit(fn: Any, job: Any = None, /, *args: Any, **kwargs: Any) -> Any:
        if fn is _boot_probe:
            fut = real_submit(fn, *args, **kwargs)
            # initializer runs before the first task: boot_ready == fully warmed
            fut.add_done_callback(lambda _f: events.append(("boot_ready", time.perf_counter(), -1)))
            return fut
        run_index = getattr(job, "run_index", -1)
        events.append(("dispatch", time.perf_counter(), run_index))
        fut = real_submit(fn, job, *args, **kwargs)
        fut.add_done_callback(
            lambda _f: events.append(("complete", time.perf_counter(), run_index))
        )
        return fut

    pool.submit = timed_submit


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def mode_sequential(args) -> dict:
    text = Path(args.text_file).read_text() if args.text_file else args.text
    if args.lang == "auto":
        # Rough heuristic for the spike: non-ASCII letters -> fr, else en.
        lang = "fr" if any(ord(c) > 0x7F for c in text) else "en"
    else:
        lang = args.lang
    cache, runs, load_s = build_runs_for(args, text, lang)
    audio_runs = [r for r in runs if r.kind == "audio"]
    pause_runs = [r for r in runs if r.kind == "pause"]
    print(
        f"model_load_s={load_s:.1f} runs={len(runs)} (audio={len(audio_runs)} pause={len(pause_runs)}) lang={lang}"
    )
    if args.seed is not None:
        import torch

        torch.manual_seed(args.seed)
    wall, ttfb, samples, total = stream_runs(runs, cache)
    result = {
        "mode": "sequential",
        "backend": "sequential",
        "workers": 1,
        "lang": lang,
        "n_runs": len(runs),
        "wall_s": round(wall, 2),
        "ttfb_s": round(ttfb, 3) if ttfb is not None else None,
        "total_samples": total,
        "peak_rss_kb": peak_rss_kb(),
        "vmhwm_kb": vmhwm_kb(),
        "samples_per_run": samples,
        "model_load_s": round(load_s, 1),
    }
    print(json.dumps(result, indent=2))
    return result


def mode_parallel(args) -> dict:
    """Drive the SHIPPED parallel path (T6 + FIX WAVE part 2), mirroring
    pocket_tts_stream.cli.generate for --parallel N end to end:

    1. create + force-boot the spawn pool BEFORE build_runs (one trivial
       submit per worker — ProcessPoolExecutor spawns lazily on submit), so
       worker boot + model pre-warm overlap run construction, exactly like
       the CLI;
    2. build the runs through the same warm build cache the CLI uses
       (R16(4) preload outside the timed window);
    3. call ``tts_run_parallel`` with ``pool=`` and
       ``head_model_cache=``(the warm build cache — no fresh parent cache
       build on the head fast path).

    Apples-to-apples with `mode_sequential`: same text/chunking/seed; both
    sides exclude the untimed setup (sequential model load / parallel pool
    boot) the same way the product path overlaps it with build_runs. The
    worker count is clamped against the pre-build_runs run ESTIMATE (the
    exact count needs the chunker), mirroring the CLI; the head fast-path
    reuses the warm cache, so `ttfb_s` is the clean first-chunk TTFB — the
    `head_fresh_load_s` probe is reference-only now (no longer paid).
    """
    text = Path(args.text_file).read_text() if args.text_file else args.text
    lang = (
        args.lang if args.lang != "auto" else ("fr" if any(ord(c) > 0x7F for c in text) else "en")
    )
    from pocket_tts_stream.cli import (
        _MAX_PARALLEL_WORKERS,
        _cache_kwargs,
        _estimate_audio_runs,
        _prewarm_languages,
    )
    from pocket_tts_stream.model_cache import LANGUAGE_MAP, ModelCache
    from pocket_tts_stream.parallel_budget import (
        PER_MODEL_RSS_MB,
        UNKNOWN_LANGUAGE_RSS_MB,
        clamp_workers,
    )
    from pocket_tts_stream.tts_parallel import _close_pool, create_parallel_pool, tts_run_parallel
    from pocket_tts_stream.tts_run import DEFAULT_FRAMES_AFTER_EOS, MAX_TOKEN_PER_CHUNK

    cache_kwargs = _cache_kwargs(
        args.temperature, args.sampler_decode_steps, args.noise_clamp, args.eos_threshold, False
    )

    peaks: dict[int, int] = {}
    cpu_ticks: dict[int, int] = {}
    # T6-rebench timeline: (kind, perf_counter, run_index); kind in
    # {boot_ready, dispatch, complete, emit}, -1 = boot (not a run index).
    events: list[tuple[str, float, int]] = []
    stop = threading.Event()
    sampler = threading.Thread(target=_sample_children, args=(peaks, cpu_ticks, stop), daemon=True)
    samples: dict[int, int] = {}

    def on_done(index: int, n: int) -> None:
        samples[index] = n
        events.append(("emit", time.perf_counter(), index))

    if args.seed is not None:
        import torch

        torch.manual_seed(args.seed)

    sampler.start()
    # SHIPPED CLI FLOW: early pool (languages = marker scan + default; the
    # audio-run count is only exact after build_runs, so the clamp uses the
    # run estimate), force-booted so pre-warm overlaps build_runs below.
    preload_languages = _prewarm_languages(text, lang)
    requested = min(args.parallel, _MAX_PARALLEL_WORKERS)
    workers = clamp_workers(
        requested, set(preload_languages), _estimate_audio_runs(text, args.max_chars)
    )
    t_pool = time.perf_counter()
    pool = create_parallel_pool(
        cache_kwargs, preload_languages, workers, DEFAULT_FRAMES_AFTER_EOS, MAX_TOKEN_PER_CHUNK
    )
    _instrument_submit(pool, events)
    for _ in range(workers):
        pool.submit(_boot_probe)
    print(
        f"[pool] {workers} worker(s) pre-warming {sorted(preload_languages)} "
        "(boot overlaps build_runs)",
        flush=True,
    )

    cache, runs, load_s = build_runs_for(args, text, lang)
    build_s = time.perf_counter() - t_pool
    audio_runs: list[Run] = []
    languages: set[str] = set()
    for r in runs:
        if r.kind != "pause" and r.text.strip() and r.state is not None and r.language is not None:
            audio_runs.append(r)
            languages.add(r.language)
    if args.parallel_window > 0:
        window = max(args.parallel_window, workers)
    else:
        window = 2 * workers
    print(
        f"[pool] build_runs done in {build_s:.2f}s "
        f"({len(audio_runs)} audio run(s)); dispatching to warm pool",
        flush=True,
    )

    t0 = time.perf_counter()
    cpu_at_start = dict(cpu_ticks)
    ttfb = None
    total = 0
    try:
        for chunk in tts_run_parallel(
            runs,
            cache_kwargs,
            workers=workers,
            window=window,
            seed=args.seed,
            on_run_done=on_done,
            frames_after_eos=DEFAULT_FRAMES_AFTER_EOS,
            max_tokens=MAX_TOKEN_PER_CHUNK,
            head_model_cache=cache,
            pool=pool,
        ):
            if ttfb is None:
                ttfb = time.perf_counter() - t0
            total += chunk.size
        wall = time.perf_counter() - t0
    finally:
        _close_pool(pool)  # safety net; the executor normally consumed it
        stop.set()
        sampler.join(timeout=2.0)
    parent_peak_kb = peak_rss_kb()

    t_load = time.perf_counter()
    ModelCache(**cache_kwargs).get(lang)
    head_load_s = time.perf_counter() - t_load

    # Model workers dwarf everything else a pool spawns (resource_tracker
    # ~18 MB); 500 MB separates them from a worker that imported torch but
    # loaded no model (~<500 MB).
    model_worker_peaks = sorted((p for p in peaks.values() if p >= 500_000), reverse=True)[:workers]
    model_pids = [
        pid for pid, hwm in sorted(peaks.items(), key=lambda kv: -kv[1]) if hwm >= 500_000
    ][:workers]

    # timeline: run events rel t0 (tts_run_parallel start), boot_ready rel t_pool
    clk_tck = os.sysconf("SC_CLK_TCK")
    boot_ready = sorted(t - t_pool for kind, t, _ in events if kind == "boot_ready")
    timeline: dict[int, dict[str, float]] = {}
    for kind, t, index in events:
        if index >= 0:
            timeline.setdefault(index, {})[kind] = round(t - t0, 2)
    boot_tail_s = max(0.0, max(boot_ready, default=0.0) - (t0 - t_pool))
    worker_cpu_s = (
        sum((cpu_ticks.get(pid, 0) - cpu_at_start.get(pid, 0)) for pid in model_pids) / clk_tck
    )

    result = {
        "mode": "parallel",
        "backend": "parallel",
        "workers": workers,
        "requested": args.parallel,
        "window": window,
        "lang": lang,
        "n_runs": len(runs),
        "n_audio_runs": len(audio_runs),
        "preload_languages": sorted(preload_languages),
        "build_runs_s": round(build_s, 2),
        "wall_s": round(wall, 2),
        "ttfb_s": round(ttfb, 3) if ttfb is not None else None,
        "ttfb_excl_head_load_s": round(ttfb - head_load_s, 3) if ttfb is not None else None,
        "head_fresh_load_s": round(head_load_s, 1),
        "total_samples": total,
        "parent_peak_rss_kb": parent_peak_kb,
        "parent_cache_models": sorted(cache.models),
        "child_peaks_kb": dict(sorted(peaks.items())),
        "workers_peak_kb": sum(model_worker_peaks),
        "per_worker_rss_mb": [
            PER_MODEL_RSS_MB.get(LANGUAGE_MAP.get(l, l), UNKNOWN_LANGUAGE_RSS_MB)
            for l in sorted(languages)
        ],
        "samples_per_run": samples,
        "model_load_s": round(load_s, 1),
        "boot_ready_s": [round(x, 2) for x in boot_ready],
        "boot_tail_s": round(boot_tail_s, 2),
        "worker_cpu_during_wall_s": round(worker_cpu_s, 1),
        "worker_idle_during_wall_s": round(max(0.0, workers * wall - worker_cpu_s), 1),
        "run_timeline": {str(i): timeline[i] for i in sorted(timeline)},
    }
    print(json.dumps(result, indent=2))
    return result


def mode_spike(args) -> dict:
    text = Path(args.text_file).read_text() if args.text_file else args.text
    lang = (
        args.lang if args.lang != "auto" else ("fr" if any(ord(c) > 0x7F for c in text) else "en")
    )
    cache, runs, load_s = build_runs_for(args, text, lang)
    audio_runs = [r for r in runs if r.kind == "audio"]
    batch = audio_runs[: args.batch]
    print(
        f"probe-b batch: {len(batch)} audio runs (of {len(audio_runs)}), lang={lang}, model_load_s={load_s:.1f}"
    )
    report: dict = {"lang": lang, "batch_runs": len(batch), "workers": args.workers}

    # --- probe b: spawn vs threads -----------------------------------------
    import torch

    torch.set_num_threads(1)

    def split(seq, parts):
        k, m = divmod(len(seq), parts)
        return [seq[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(parts)]

    batches = [b for b in split(batch, args.workers) if b]

    # sequential reference over the same batch
    t0 = time.perf_counter()
    seq_wall, seq_ttfb, _, seq_total = stream_runs(batch, cache)
    report["sequential_ref"] = {
        "wall_s": round(seq_wall, 2),
        "ttfb_s": round(seq_ttfb, 3) if seq_ttfb is not None else None,
        "total_samples": seq_total,
    }
    print(f"sequential_ref: wall={seq_wall:.2f}s ttfb={seq_ttfb:.3f}s samples={seq_total}")

    mp_ctx = multiprocessing.get_context("spawn")
    initargs = (
        args.temperature,
        args.sampler_decode_steps,
        args.noise_clamp,
        args.eos_threshold,
        lang,
    )
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp_ctx, initializer=_worker_init, initargs=initargs
    ) as pool:
        t0 = time.perf_counter()
        futures = [pool.submit(_worker_synthesize, b) for b in batches]
        spawn_results = [f.result() for f in futures]
        spawn_wall = time.perf_counter() - t0
    report["spawn"] = {"wall_s": round(spawn_wall, 2), "workers": spawn_results}
    print(f"spawn-{args.workers}: wall={spawn_wall:.2f}s -> {json.dumps(spawn_results)}")

    # threads share the parent cache (pocket-tts is NOT thread-safe — G7).
    # Deferred to the END of spike mode: a crash here (segfault) must not
    # take down the other probe results, which are already printed.
    def threads_probe() -> None:
        def thread_job(runs_):
            t0 = time.perf_counter()
            try:
                wall, ttfb, _, total = stream_runs(runs_, cache)
                return {
                    "wall_s": round(wall, 2),
                    "ttfb_s": round(ttfb, 3) if ttfb is not None else None,
                    "total_samples": total,
                    "error": None,
                }
            except Exception as exc:  # noqa: BLE001 - a spike probe records, never crashes the harness
                return {
                    "wall_s": round(time.perf_counter() - t0, 2),
                    "error": f"{type(exc).__name__}: {exc}",
                }

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            t0 = time.perf_counter()
            futures = [pool.submit(thread_job, b) for b in batches]
            thread_results = [f.result() for f in futures]
            thread_wall = time.perf_counter() - t0
        report["threads"] = {"wall_s": round(thread_wall, 2), "workers": thread_results}
        print(f"threads-{args.workers}: wall={thread_wall:.2f}s -> {json.dumps(thread_results)}")
        print(json.dumps(report, indent=2, default=str))

    print("threads probe deferred to end of spike mode (crash isolation)", flush=True)
    _deferred_threads_probe = threads_probe

    # --- probe c: picklability ---------------------------------------------
    pickle_report = {}
    try:
        pickle.dumps(cache)
        pickle_report["ModelCache"] = "UNEXPECTEDLY PICKLED (must fail)"
    except TypeError as exc:
        pickle_report["ModelCache"] = f"fails as expected: TypeError: {exc}"
    except Exception as exc:  # noqa: BLE001
        pickle_report["ModelCache"] = f"fails (unexpected type): {type(exc).__name__}: {exc}"

    for probe_lang, probe_text in (
        ("en", "The quick brown fox jumps over the lazy dog."),
        (lang, text),
    ):
        _, probe_runs, _ = build_runs_for(args, probe_text, probe_lang)
        state_run = next((r for r in probe_runs if r.kind == "audio" and r.state is not None), None)
        if state_run is None:
            pickle_report[f"state:{probe_lang}"] = "no audio run with state — skipped"
            continue
        blob = pickle.dumps(state_run.state)
        restored = pickle.loads(blob)
        src_state = state_run.state or {}
        keys_ok = (
            isinstance(restored, dict)
            and set(restored) == set(src_state)
            and all(
                restored[k].shape == src_state[k].shape
                for k in src_state
                if hasattr(src_state[k], "shape")
            )
        )
        model = cache.get(probe_lang)
        n = synth_one_state(model, restored, probe_text[:80])
        pickle_report[f"state:{probe_lang}"] = {
            "bytes": len(blob),
            "keys_shapes_intact": keys_ok,
            "roundtrip_synth_samples": n,
            "ok": bool(keys_ok and n > 0),
        }
        print(f"pickle state:{probe_lang}: {pickle_report[f'state:{probe_lang}']}")
    report["pickle"] = pickle_report

    # --- probe d: fresh-per-worker ModelCache (already exercised by the spawn
    # pool above; assert it explicitly with a dedicated one-shot worker) ------
    with ProcessPoolExecutor(
        max_workers=1, mp_context=mp_ctx, initializer=_worker_init, initargs=initargs
    ) as pool:
        one = pool.submit(_worker_synthesize, batch[:1]).result()
    report["fresh_worker_cache"] = one
    print(f"fresh-worker-cache: {json.dumps(one)}")

    # --- probe f: BrokenProcessPool -----------------------------------------
    t0 = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=2, mp_context=mp_ctx) as pool:
            # crash submitted FIRST; survivors sleep 0.5s so they are still
            # pending/running when the crash is detected
            tags = ("CRASHNOW", "a", "b", "c")
            futures = {pool.submit(_worker_maybe_crash, t): t for t in tags}
            done, pending = {}, {}
            for fut, tag in futures.items():
                try:
                    done[tag] = fut.result(timeout=60)
                except Exception as exc:  # noqa: BLE001
                    pending[tag] = f"{type(exc).__name__}: {exc}"
        crash_phase_s = time.perf_counter() - t0
        # rebuild and re-dispatch the survivors that never produced "ok:"
        t1 = time.perf_counter()
        redo = [t for t in tags if t != "CRASHNOW" and t not in done]
        with ProcessPoolExecutor(max_workers=2, mp_context=mp_ctx) as pool2:
            recovered = list(pool2.map(_worker_maybe_crash, redo))
        rebuild_s = time.perf_counter() - t1
        report["broken_pool"] = {
            "crash_phase_s": round(crash_phase_s, 2),
            "survivors_ok": sorted(done),
            "failures": pending,
            "rebuild_s": round(rebuild_s, 2),
            "recovered": sorted(recovered),
            "verdict": "pool rebuilt + re-dispatch ok",
        }
    except BrokenExecutor as exc:
        report["broken_pool"] = {"verdict": f"BrokenExecutor escaped probe wrapper: {exc}"}
    print(f"broken_pool: {json.dumps(report['broken_pool'])}")

    _deferred_threads_probe()

    print(json.dumps(report, indent=2, default=str))
    return report


def mode_rss_one(args) -> dict:
    """Load ONE model in this fresh process; print per-model peak RSS."""
    from pocket_tts_stream.model_cache import ModelCache

    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ[
        "OPENBLAS_NUM_THREADS"
    ] = "1"
    base_kb = vmhwm_kb()
    t0 = time.perf_counter()
    cache = ModelCache(temp=None, sampler_decode_steps=1, noise_clamp=None, eos_threshold=-4.0)
    cache.get(args.lang)
    load_s = time.perf_counter() - t0
    out = {
        "lang": args.lang,
        "load_s": round(load_s, 1),
        "peak_rss_kb": peak_rss_kb(),
        "vmhwm_kb": vmhwm_kb(),
        "base_kb": base_kb,
    }
    print("RSS_ONE " + json.dumps(out))
    return out


def mode_rss(args) -> dict:
    """Driver: one fresh subprocess per language; per-model (non-cumulative) RSS."""
    results = {}
    for lang in args.langs.split(","):
        lang = lang.strip()
        cmd = [sys.executable, str(Path(__file__).resolve()), "--mode", "rss-one", "--lang", lang]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                cwd=str(REPO_ROOT),
                check=False,
            )
            wall = time.perf_counter() - t0
            line = next((l for l in proc.stdout.splitlines() if l.startswith("RSS_ONE ")), None)
            if line is not None:
                results[lang] = json.loads(line[len("RSS_ONE ") :])
                results[lang]["driver_wall_s"] = round(wall, 1)
            else:
                tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
                results[lang] = {
                    "error": f"rc={proc.returncode}",
                    "tail": tail,
                    "note": "fallback: use measured sibling value",
                }
        except subprocess.TimeoutExpired:
            results[lang] = {
                "error": f"timeout after {args.timeout}s",
                "note": "fallback: use measured sibling value",
            }
        print(f"{lang}: {json.dumps(results[lang])}", flush=True)
    print(json.dumps(results, indent=2))
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode", required=True, choices=["sequential", "spike", "rss", "rss-one", "parallel"]
    )
    p.add_argument("--text-file")
    p.add_argument("--text")
    p.add_argument(
        "--lang", default="auto", help="language code/name, or 'auto' (non-ASCII heuristic fr/en)"
    )
    p.add_argument("--voice", default=None, help="voice source (None = built-in)")
    p.add_argument("--voices-dir", default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max-chars", type=int, default=120)
    p.add_argument("--batch", type=int, default=4, help="audio runs used for probe b")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--sampler-decode-steps", type=int, default=1)
    p.add_argument("--noise-clamp", type=float, default=None)
    p.add_argument("--eos-threshold", type=float, default=-4.0)
    p.add_argument("--langs", default="en,fr", help="comma list for --mode rss")
    p.add_argument("--timeout", type=int, default=420, help="per-model timeout (s)")
    p.add_argument(
        "--parallel", type=int, default=2, help="requested worker count for --mode parallel"
    )
    p.add_argument(
        "--parallel-window",
        type=int,
        default=0,
        help="max jobs in flight (0 = 2x workers, >= workers)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed (torch.manual_seed once; per-run in the parallel executor)",
    )
    args = p.parse_args()

    if args.mode == "parallel" and args.parallel < 1:
        p.error("--parallel must be >= 1 for --mode parallel")

    if args.mode == "sequential":
        mode_sequential(args)
    elif args.mode == "spike":
        mode_spike(args)
    elif args.mode == "rss":
        mode_rss(args)
    elif args.mode == "parallel":
        mode_parallel(args)
    else:
        mode_rss_one(args)


if __name__ == "__main__":
    main()
