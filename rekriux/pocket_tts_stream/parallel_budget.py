"""Per-model memory budget for the experimental parallel executor.

`PER_MODEL_RSS_MB` holds the peak resident memory (VmHWM) of each
pocket-tts model, measured in fresh subprocesses on 2026-09-09 against
pocket-tts 3.0.2 (`.omo/evidence/task-1-spike.txt`, Probe E; values include
the ~23 MB interpreter base — the conservative choice). `clamp_workers()`
turns that table into a worker-count bound: the parent process already holds
one copy of every batch language (it loaded the models to build run states),
and every spawn worker loads its own copy of each of them again.

The table can go stale: pocket-tts is deliberately unpinned, so a newer
release may resize existing models or add languages this table does not
know. Unknown languages fall back to `UNKNOWN_LANGUAGE_RSS_MB` (the largest
measured value — under-budgets workers, never over-budgets them) and a
runtime re-probe of the live models is advisable before trusting these
numbers on a different pocket-tts version.
"""

from __future__ import annotations

import logging
import os

from pocket_tts_stream.model_cache import LANGUAGE_MAP

__all__ = [
    "PER_MODEL_RSS_MB",
    "UNKNOWN_LANGUAGE_RSS_MB",
    "clamp_workers",
]

logger = logging.getLogger(__name__)

#: Peak RSS per model in MB (VmHWM, subprocess-probed 2026-09-09 on
#: pocket-tts 3.0.2 — see module docstring). Keys are the full
#: `KNOWN_LANGUAGES` names; short codes must be resolved via `LANGUAGE_MAP`
#: before lookup.
PER_MODEL_RSS_MB: dict[str, int] = {
    "english": 1010,
    "english_2026-01": 1153,
    "english_2026-04": 1011,
    "english_2026-04_24l": 2912,
    "french_24l": 2308,
    "german_24l": 2411,
    "spanish_24l": 2409,
    "italian": 1106,
    "portuguese": 1106,
}

#: Fallback RSS for a language missing from `PER_MODEL_RSS_MB`: the largest
#: measured value, so an unknown (likely newer, unmeasured) model can only
#: make the worker budget more conservative, never less.
UNKNOWN_LANGUAGE_RSS_MB: int = max(PER_MODEL_RSS_MB.values())

#: Source of MemAvailable on Linux (stdlib only; psutil is not a dependency).
_MEMINFO = "/proc/meminfo"


def _available_ram_mb() -> int:
    """Available RAM in MB from `/proc/meminfo` `MemAvailable`.

    Raises `OSError` if the file is unreadable (or `/proc` does not exist)
    and `ValueError` if `MemAvailable` is missing or unparseable.
    """
    with open(_MEMINFO, encoding="ascii") as meminfo:
        for line in meminfo:
            if line.startswith("MemAvailable:"):
                # e.g. "MemAvailable:  23983456 kB" -> MB
                return int(line.split()[1]) // 1024
    raise ValueError(f"MemAvailable not found in {_MEMINFO}")


def clamp_workers(requested: int, languages: set[str], n_runs: int) -> int:
    """Clamp a requested worker count to CPU, batch-size and RAM bounds (D7).

    `W = min(requested, cpu_count - 1, n_runs, (avail_RAM - parent_RSS) //
    worker_RSS)` where `parent_RSS` is the sum of per-model RSS over the
    DISTINCT batch languages (the parent loaded them to build run states) and
    `worker_RSS` is the same sum again (each spawn worker builds its own
    `ModelCache`, i.e. one copy of every batch language per worker). Short
    codes are resolved through `LANGUAGE_MAP`; a language missing from the
    table falls back to `UNKNOWN_LANGUAGE_RSS_MB` with a warning (staleness).

    If the RAM probe fails, the fallback is W=1 with a warning — never the
    RAM-unaware `cpu_count - 1`, which would lose the memory guard exactly
    where it matters (24l models). The result is at least 1: when even one
    worker does not fit in RAM, W=1 is returned with a warning and the
    executor's own guards handle the rest. With no model languages in the
    batch, the RAM term is skipped entirely (nothing to budget).
    """
    bounds: list[int] = [requested, max((os.cpu_count() or 1) - 1, 1), n_runs]

    worker_rss = 0
    for lang in languages:
        full = LANGUAGE_MAP.get(lang, lang)
        rss = PER_MODEL_RSS_MB.get(full)
        if rss is None:
            logger.warning(
                "no measured RSS for language %r; budgeting conservative fallback %d MB",
                lang,
                UNKNOWN_LANGUAGE_RSS_MB,
            )
            rss = UNKNOWN_LANGUAGE_RSS_MB
        worker_rss += rss

    if worker_rss:
        try:
            avail = _available_ram_mb()
        except (OSError, ValueError):
            logger.warning(
                "RAM probe via %s failed; clamping parallel workers to 1", _MEMINFO
            )
            return 1
        ram_bound = (avail - worker_rss) // worker_rss
        if ram_bound < 1:
            logger.warning(
                "RAM budget fits no parallel worker (avail %d MB, batch models "
                "%d MB); clamping to 1",
                avail,
                worker_rss,
            )
            return 1
        bounds.append(ram_bound)

    workers = min(bounds)
    if workers < 1:
        logger.warning(
            "no parallel workers justified (requested=%d, n_runs=%d); clamping to 1",
            requested,
            n_runs,
        )
        return 1
    return workers
