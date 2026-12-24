"""T5 — the parallel executor (``tts_run_parallel``) and the CLI's parallel guards.

Two patterns, both fully offline (no model download, no network, no pool for
the CLI tests):

- **Executor-level tests** construct ``Run`` objects directly (small dict
  states — T1 proved states pickle across spawn) and hand ``tts_run_parallel``
  a ``cache_kwargs`` whose ``loader`` is a MODULE-LEVEL function in this file:
  module-level functions pickle by reference, so the spawn children import
  this module (pytest's basedir ``sys.path`` entry propagates through the
  spawn preparation data — probe-verified) and build the same fake model on
  the worker side. The fake model yields three deterministic chunks per
  stream call: a state-derived part (voice identity), a language-derived part
  (language routing) and a ``torch.rand`` part (the RNG stream — this is what
  makes the seed-determinism test bind, since the executor seeds
  ``torch.manual_seed(seed + run_index)`` per run). Run-identity hooks ride
  inside the state dict: ``state["wait_for"]`` polls a barrier file before
  yielding and ``state["release"]`` writes it — a deterministic cross-worker
  completion barrier, never a sleep race. Emitted shape (FIX B, 238fcc6): the
  HEAD run streams its chunks one-by-one from the parent — the fake model's
  ``_HEAD_CHUNKS`` chunks arrive as ``_HEAD_CHUNKS`` yielded arrays, contiguous
  and first in index order — while every non-head audio run is yielded as ONE
  whole array, so an N-audio-run batch emits ``_HEAD_CHUNKS + (N - 1)``
  arrays (plus one array per pause).
- **CLI guard tests** are pure in-process (typer ``CliRunner``, the
  tests/test_cli.py pattern): the CUDA/quantize guards raise BEFORE any pool
  is created, so ``torch.cuda.is_available`` is monkeypatched per test and
  nothing spawns. The quantize test patches CUDA to False explicitly (the
  guards run CUDA-first — the T4 snippet gotcha).

The timeout/crash tests' outcomes are worker-boot-time-INDEPENDENT by design
(T3 learning: a pool co-flier's fate depends on boot speed vs ``timeout_s``):
the wedged run trips its deadline on both attempts whatever the boot time,
and innocent runs re-dispatch alone after each pool loss (suspect
isolation). The timeout test's only pool run is the wedged one; the head run
(parent fast-path) is the guaranteed-real survivor.
"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

# Same bootstrap as tests/test_cli.py: conftest already inserts the project
# root, but this module is ALSO imported by spawn children (the fake loader
# unpickles by reference) — keep the guard harmless either way.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from pocket_tts_stream import tts_parallel
from pocket_tts_stream.model_cache import ModelCache, ModelLoadError
from pocket_tts_stream.state import Run
from pocket_tts_stream.tts_parallel import (
    FAULT_ENV,
    _Job,
    _worker_synthesize,
    create_parallel_pool,
    tts_run_parallel,
)

# ---------------------------------------------------------------------------
# Fakes (module level — everything that crosses the spawn boundary must be
# picklable by reference; nested functions fail with "Can't get local object",
# the T3 gotcha).
# ---------------------------------------------------------------------------

_STATE_SAMPLES = 4  # state/voice identity part
_LANG_SAMPLES = 2  # language-routing part
_RNG_SAMPLES = 3  # torch.rand part (the seeded RNG stream)
_RUN_SAMPLES = _STATE_SAMPLES + _LANG_SAMPLES + _RNG_SAMPLES

#: Chunks the fake model yields per stream call. FIX B (238fcc6): the HEAD run
#: streams these one-by-one from the parent; pool runs yield ONE concatenated
#: array instead, so an N-audio-run batch emits ``_HEAD_CHUNKS + (N - 1)``
#: arrays (unless a head chunk/gen failure trims the head's count).
_HEAD_CHUNKS = 3

_EXECUTOR_LOGGER = "pocket_tts_stream.tts_parallel"


def _lang_value(language: str) -> float:
    """A deterministic, distinct-per-language audio level."""
    return float(sum(language.encode("utf-8")) % 100) / 100.0


def _await_barrier(path: str, timeout_s: float = 15.0) -> None:
    """Bounded poll for a release file (a worker-side wait, fake model only)."""
    deadline = time.monotonic() + timeout_s
    marker = Path(path)
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.005)


class _SpawnModel:
    """Worker-side fake TTS model: audio encodes (state, language, RNG).

    Samples 0..3 repeat the run state's ``value`` (voice distinctness), 4..5
    the model language's level (language routing), 6..8 are ``torch.rand``
    (consumes the executor's per-run seeded RNG stream).
    """

    def __init__(self, language: str) -> None:
        self.language = language

    def generate_audio_stream(
        self,
        model_state: dict[str, Any],
        text_to_generate: str,
        frames_after_eos: int | None,
        max_tokens: int,
        copy_state: bool,
    ) -> Iterator[Any]:
        state = model_state
        wait_for = state.get("wait_for")
        if wait_for is not None:
            _await_barrier(str(wait_for))
        yield np.full(_STATE_SAMPLES, float(state["value"]), dtype=np.float32)
        yield np.full(_LANG_SAMPLES, _lang_value(self.language), dtype=np.float32)
        import torch

        yield torch.rand(_RNG_SAMPLES)
        release = state.get("release")
        if release is not None:
            Path(str(release)).write_text("released", encoding="utf-8")


def _spawn_loader(**kwargs: object) -> _SpawnModel:
    """The executor tests' ``ModelCache`` loader (pickles by reference)."""
    return _SpawnModel(str(kwargs["language"]))


def _loadfail_loader(**kwargs: object) -> _SpawnModel:
    """A loader that loads ``english`` and fails every other language (D10)."""
    if str(kwargs["language"]) != "english":
        raise ValueError("simulated model load failure")
    return _SpawnModel("english")


def _spawn_cache_kwargs() -> dict[str, Any]:
    """``cache_kwargs`` rebuilding the fake-model cache in parent and workers."""
    return {"loader": _spawn_loader}


def _audio_run(index: int, value: float, language: str = "english", **hooks: str) -> Run:
    """An audio run whose fake audio is fully determined by ``value``/language."""
    state: dict[str, Any] = {"value": value}
    state.update(hooks)
    return Run("audio", language, state, "alba", None, f"  chunk {index}  ", None)


def _expected_parts(value: float, language: str) -> tuple[np.ndarray, np.ndarray]:
    """The (state part, language part) the fake model must yield for a run."""
    return (
        np.full(_STATE_SAMPLES, value, dtype=np.float32),
        np.full(_LANG_SAMPLES, _lang_value(language), dtype=np.float32),
    )


def _parts(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slice one run's yielded audio into its (state part, language part)."""
    return (audio[:_STATE_SAMPLES], audio[_STATE_SAMPLES : _STATE_SAMPLES + _LANG_SAMPLES])


def _expected_audio(value: float, language: str, seed: int, run_index: int) -> np.ndarray:
    """The exact full audio the fake model yields for a seeded run.

    The executor seeds ``torch.manual_seed(seed + run_index)`` right before
    the stream call, so the ``torch.rand`` part is recomputable here.
    """
    import torch

    torch.manual_seed(seed + run_index)
    rng = torch.rand(_RNG_SAMPLES).numpy()
    state_part, lang_part = _expected_parts(value, language)
    return np.concatenate([state_part, lang_part, rng])


def _collector(done: list[tuple[int, int]]) -> Callable[[int, int], None]:
    """An ``on_run_done`` that records ``(index, samples)`` in call order."""

    def on_run_done(index: int, samples: int) -> None:
        done.append((index, samples))

    return on_run_done


# ---------------------------------------------------------------------------
# CLI guards (in-process, no pool) — the tests/test_cli.py invoke pattern.
# ---------------------------------------------------------------------------


def _invoke(*argv: str):
    """Run the ``generate`` command in-process; return the click ``Result``."""
    from pocket_tts_stream.cli import app

    return CliRunner().invoke(app, list(argv))


def _all_output(result) -> str:
    """stdout + stderr regardless of which click attribute they landed in."""
    parts = []
    for attr in ("output", "stdout", "stderr"):
        value = getattr(result, attr, None)
        if isinstance(value, str) and value:
            parts.append(value)
    return "\n".join(parts)


def test_cli_refuses_parallel_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    result = _invoke("--parallel", "2", "hello")

    assert result.exit_code == 2
    assert "parallel mode is CPU-only" in _all_output(result)


def test_cli_refuses_parallel_with_quantize(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    # The guards run CUDA-first: pin CUDA off so the quantize guard is the
    # one that fires (the T4 snippet gotcha), on any box.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = _invoke("--parallel", "2", "--quantize", "hello")

    assert result.exit_code == 2
    assert "parallel+quantize not supported" in _all_output(result)


def test_cli_dry_with_parallel_prints_runs_and_never_creates_a_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import multiprocessing

    import torch

    def _no_pool(*args: object, **kwargs: object):
        raise AssertionError("--dry must return before any pool is created")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(multiprocessing, "get_context", _no_pool)
    result = _invoke("--dry", "--parallel", "2", "hello world")

    assert result.exit_code == 0
    assert "run: (" in _all_output(result)  # the dry path completed normally


def test_dry_model_factory_returns_the_cli_located_stand_in() -> None:
    # M4 (plan-locked): the dry stand-in lives in pocket_tts_stream/cli.py,
    # not in conftest — this import is the pin.
    from pocket_tts_stream.cli import _dry_model_factory, _DryModel

    model = ModelCache(loader=_dry_model_factory).get("en")

    assert isinstance(model, _DryModel)
    state = model.get_state_for_audio_prompt("x")
    assert state["dry"] is True
    assert state["language"] == "english"  # the short code was resolved


# ---------------------------------------------------------------------------
# Executor — ordering under shuffled completion.
# ---------------------------------------------------------------------------


def test_parallel_emits_in_index_order_when_workers_complete_out_of_order(tmp_path: Path) -> None:
    """Run 1's job physically cannot finish until run 3's job releases it
    (a barrier file), so completions land 2, 3, 1 while the head (run 0,
    parent fast-path) is already in the reorder buffer. The emitter must
    hold everything until 1 arrives, then emit the whole in-order prefix."""
    barrier = str(tmp_path / "barrier")
    runs = [
        _audio_run(0, 0.25),
        _audio_run(1, 0.5, wait_for=barrier),
        _audio_run(2, 0.75),
        _audio_run(3, -0.5, release=barrier),
    ]
    done: list[tuple[int, int]] = []

    chunks = list(
        tts_run_parallel(
            runs, _spawn_cache_kwargs(), workers=2, window=3, on_run_done=_collector(done)
        )
    )

    # Emitted shape: the head (run 0) streams its 3 fake-model chunks first,
    # then ONE whole array per pool run, in index order.
    assert len(chunks) == _HEAD_CHUNKS + 3
    head_audio = np.concatenate(chunks[:_HEAD_CHUNKS])
    state_part, lang_part = _parts(head_audio)
    expected_state, expected_lang = _expected_parts(0.25, "english")
    assert np.array_equal(state_part, expected_state)  # the head's own audio
    assert np.array_equal(lang_part, expected_lang)
    for audio, run in zip(chunks[_HEAD_CHUNKS:], runs[1:]):
        state = run.state
        assert state is not None  # audio runs always carry their state
        state_part, lang_part = _parts(audio)
        expected_state, expected_lang = _expected_parts(float(state["value"]), str(run.language))
        assert np.array_equal(state_part, expected_state)  # this run's own audio
        assert np.array_equal(lang_part, expected_lang)
    assert done == [(0, _RUN_SAMPLES), (1, _RUN_SAMPLES), (2, _RUN_SAMPLES), (3, _RUN_SAMPLES)]
    assert Path(barrier).exists()  # run 3 really released -> run 1 really waited


# ---------------------------------------------------------------------------
# Executor — seed determinism (D11): parallel == parallel, same seed + batch.
# ---------------------------------------------------------------------------


def test_same_seed_reproduces_identical_parallel_output() -> None:
    values = [0.25, 0.5, -0.25]
    runs = [_audio_run(i, value) for i, value in enumerate(values)]

    first = list(tts_run_parallel(runs, _spawn_cache_kwargs(), workers=1, window=2, seed=1234))
    second = list(tts_run_parallel(runs, _spawn_cache_kwargs(), workers=1, window=2, seed=1234))

    # Head streams _HEAD_CHUNKS chunks; the other runs one whole array each.
    assert len(first) == len(second) == _HEAD_CHUNKS + 2
    head_a = np.concatenate(first[:_HEAD_CHUNKS])
    head_b = np.concatenate(second[:_HEAD_CHUNKS])
    expected_head = _expected_audio(values[0], "english", 1234, 0)
    assert np.array_equal(head_a, expected_head)  # exact: the seed+index RNG stream
    assert np.array_equal(head_b, expected_head)  # D11: parallel == parallel
    for got_a, got_b, value, run_index in zip(
        first[_HEAD_CHUNKS:], second[_HEAD_CHUNKS:], values[1:], range(1, len(runs))
    ):
        expected = _expected_audio(value, "english", 1234, run_index)
        assert np.array_equal(got_a, expected)  # exact: the seed+index RNG stream
        assert np.array_equal(got_b, expected)  # D11: parallel == parallel
    # The per-run streams really differ (seed + index, not one shared seed).
    rng_a = head_a[_STATE_SAMPLES + _LANG_SAMPLES :]
    rng_b = first[_HEAD_CHUNKS][_STATE_SAMPLES + _LANG_SAMPLES :]
    assert not np.array_equal(rng_a, rng_b)


# ---------------------------------------------------------------------------
# Executor — multi-voice / multi-language states stay distinct.
# ---------------------------------------------------------------------------


def test_multi_voice_states_stay_distinct_across_the_pool() -> None:
    """Two voices x two languages in one batch: every run's audio carries its
    OWN state value and language level — no cross-contamination in flight."""
    runs = [
        _audio_run(0, 0.25, "english", voice_id="alba"),
        _audio_run(1, 0.5, "french_24l", voice_id="alba"),
        _audio_run(2, -0.25, "english", voice_id="bruno"),
        _audio_run(3, -0.5, "french_24l", voice_id="bruno"),
    ]

    chunks = list(tts_run_parallel(runs, _spawn_cache_kwargs(), workers=2, window=4))

    assert len(chunks) == _HEAD_CHUNKS + 3  # head streamed 3 chunks; every run real
    per_run_audio = [np.concatenate(chunks[:_HEAD_CHUNKS]), *chunks[_HEAD_CHUNKS:]]
    for audio, run in zip(per_run_audio, runs):
        state = run.state
        assert state is not None  # audio runs always carry their state
        state_part, lang_part = _parts(audio)
        expected_state, expected_lang = _expected_parts(float(state["value"]), str(run.language))
        assert np.array_equal(state_part, expected_state)  # its own voice state
        assert np.array_equal(lang_part, expected_lang)  # its own language's model


# ---------------------------------------------------------------------------
# Executor — timeout -> terminate -> rebuild -> re-dispatch -> silence (D10).
# ---------------------------------------------------------------------------


def test_timeout_rebuilds_pool_and_silences_the_wedged_run(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """``hang@1``: the wedged run trips ``timeout_s`` on both attempts (the
    re-dispatch wedges again) and is silenced at ``_MAX_LOSSES``; the head
    run (parent fast-path) stays real and the generator completes. The head
    is the survivor ON PURPOSE: a pool co-flier's fate would depend on
    worker boot speed vs timeout_s (the T3 finding)."""
    monkeypatch.setenv(FAULT_ENV, "hang@1")
    runs = [_audio_run(0, 0.25), _audio_run(1, 0.5)]
    done: list[tuple[int, int]] = []

    with caplog.at_level(logging.WARNING, logger=_EXECUTOR_LOGGER):
        chunks = list(
            tts_run_parallel(
                runs,
                _spawn_cache_kwargs(),
                workers=1,
                window=1,
                timeout_s=3.0,
                on_run_done=_collector(done),
            )
        )

    assert len(chunks) == _HEAD_CHUNKS  # head's streamed chunks; the wedged run yields NOTHING
    state_part, _lang_part = _parts(chunks[0])
    assert np.array_equal(state_part, _expected_parts(0.25, "english")[0])
    assert done == [(0, _RUN_SAMPLES), (1, 0)]  # index order; wedged run: 0 samples
    assert caplog.text.count("timed out") == 2  # exactly one timeout per attempt
    assert "skipped as silence" in caplog.text  # the _MAX_LOSSES give-up log


# ---------------------------------------------------------------------------
# Executor — worker death (BrokenProcessPool) -> rebuild -> redispatch (D10).
# ---------------------------------------------------------------------------


def test_broken_pool_redispatches_remaining_runs_in_order(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """``crash@1``: run 1 kills its worker on the initial wave AND on its
    solo re-dispatch (silenced at ``_MAX_LOSSES``); the innocent runs were in
    flight during at most one loss and re-dispatch alone afterwards — real
    audio for all of them, emitted in index order."""
    monkeypatch.setenv(FAULT_ENV, "crash@1")
    runs = [_audio_run(0, 0.25), _audio_run(1, 0.5), _audio_run(2, 0.75), _audio_run(3, -0.5)]
    done: list[tuple[int, int]] = []

    with caplog.at_level(logging.WARNING, logger=_EXECUTOR_LOGGER):
        chunks = list(
            tts_run_parallel(
                runs, _spawn_cache_kwargs(), workers=2, window=3, on_run_done=_collector(done)
            )
        )

    # Emitted shape: the head streams run 0's 3 chunks; run 1 silenced (no
    # chunk); run 2 and run 3 one whole array each.
    assert len(chunks) == _HEAD_CHUNKS + 2
    head_audio = np.concatenate(chunks[:_HEAD_CHUNKS])
    assert [float(_parts(audio)[0][0]) for audio in [head_audio, *chunks[_HEAD_CHUNKS:]]] == [
        0.25,
        0.75,
        -0.5,
    ]
    assert done == [(0, _RUN_SAMPLES), (1, 0), (2, _RUN_SAMPLES), (3, _RUN_SAMPLES)]
    assert "worker died" in caplog.text
    assert "failed in 2 pool attempts" in caplog.text


# ---------------------------------------------------------------------------
# Executor — failure mapping (D10): gen error skips, load error aborts.
# ---------------------------------------------------------------------------


def test_generation_error_skips_the_run_but_the_batch_continues(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """``generror@1``: that run becomes silence (G8); the rest of the batch
    is still emitted, in order, with real audio."""
    monkeypatch.setenv(FAULT_ENV, "generror@1")
    runs = [_audio_run(0, 0.25), _audio_run(1, 0.5), _audio_run(2, 0.75)]
    done: list[tuple[int, int]] = []

    with caplog.at_level(logging.ERROR, logger=_EXECUTOR_LOGGER):
        chunks = list(
            tts_run_parallel(
                runs, _spawn_cache_kwargs(), workers=1, window=2, on_run_done=_collector(done)
            )
        )

    # Emitted shape: the head streams run 0's 3 chunks; run 1 silenced (no
    # chunk); run 2 one whole array.
    assert len(chunks) == _HEAD_CHUNKS + 1
    head_audio = np.concatenate(chunks[:_HEAD_CHUNKS])
    assert [float(_parts(audio)[0][0]) for audio in [head_audio, chunks[_HEAD_CHUNKS]]] == [
        0.25,
        0.75,
    ]
    assert done == [(0, _RUN_SAMPLES), (1, 0), (2, _RUN_SAMPLES)]
    assert "generation failed in worker" in caplog.text


def test_worker_model_load_error_aborts_the_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker-side model LOAD failure propagates as ``ModelLoadError`` and
    aborts the whole batch (D10) — after the head run already streamed."""
    runs = [_audio_run(0, 0.25, "english"), _audio_run(1, 0.5, "french_24l")]
    done: list[tuple[int, int]] = []

    with pytest.raises(ModelLoadError) as excinfo:
        list(
            tts_run_parallel(
                runs,
                {"loader": _loadfail_loader},
                workers=1,
                window=2,
                on_run_done=_collector(done),
            )
        )

    assert "french_24l" in excinfo.value.reason
    assert done == [(0, _RUN_SAMPLES)]  # the head streamed, then the batch aborted


# ---------------------------------------------------------------------------
# Executor — FIX A / FIX C (238fcc6): head_model_cache= and pool= paths.
# ---------------------------------------------------------------------------


def test_head_model_cache_is_used_without_a_fresh_cache_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``head_model_cache=``: the head fast-path runs on the CALLER's cache —
    its model streams the head's chunks and no fresh parent ``ModelCache`` is
    ever built. Single-run batch: zero pool jobs, so no spawn worker boots and
    the test stays hermetic and fast."""
    gets: list[str] = []

    class _CountingHeadCache(ModelCache):
        def __init__(self) -> None:
            super().__init__(loader=_spawn_loader)

        def get(self, code: str) -> object | None:
            gets.append(str(code))
            return super().get(code)

    class _FreshCacheTripwire:
        def __init__(self, **_kwargs: object) -> None:
            raise AssertionError("a fresh ModelCache was built despite head_model_cache")

    monkeypatch.setattr(tts_parallel, "ModelCache", _FreshCacheTripwire)
    done: list[tuple[int, int]] = []

    chunks = list(
        tts_run_parallel(
            [_audio_run(0, 0.25)],
            _spawn_cache_kwargs(),
            workers=1,
            window=1,
            head_model_cache=_CountingHeadCache(),
            on_run_done=_collector(done),
        )
    )

    assert len(chunks) == _HEAD_CHUNKS  # the caller cache's model streamed chunk-by-chunk
    head_audio = np.concatenate(chunks)
    state_part, lang_part = _parts(head_audio)
    expected_state, expected_lang = _expected_parts(0.25, "english")
    assert np.array_equal(state_part, expected_state)
    assert np.array_equal(lang_part, expected_lang)
    assert gets == ["english"]  # the caller cache served the head, exactly once
    assert done == [(0, _RUN_SAMPLES)]


def test_caller_pool_is_consumed_at_normal_end_and_close_is_idempotent() -> None:
    """``pool=``: the executor runs on the caller's ``create_parallel_pool``
    pool and CONSUMES it at normal end — later submits are refused, the
    caller's late close is an idempotent no-op, and the batch completes in
    order. The pool's pre-warm kwargs and the executor's flags use the same
    defaults (T4-fix: worker globals come from the POOL's initargs)."""
    runs = [_audio_run(0, 0.25), _audio_run(1, 0.5), _audio_run(2, 0.75)]
    done: list[tuple[int, int]] = []
    pool = create_parallel_pool(_spawn_cache_kwargs(), ["english"], workers=1)

    chunks = list(
        tts_run_parallel(
            runs,
            _spawn_cache_kwargs(),
            workers=1,
            window=2,
            pool=pool,
            on_run_done=_collector(done),
        )
    )

    assert len(chunks) == _HEAD_CHUNKS + 2  # head streams 3; runs 1+2 one array each
    head_audio = np.concatenate(chunks[:_HEAD_CHUNKS])
    assert [float(_parts(audio)[0][0]) for audio in [head_audio, *chunks[_HEAD_CHUNKS:]]] == [
        0.25,
        0.5,
        0.75,
    ]
    assert done == [(0, _RUN_SAMPLES), (1, _RUN_SAMPLES), (2, _RUN_SAMPLES)]
    with pytest.raises(RuntimeError):  # consumed: the executor closed it at normal end
        pool.submit(time.sleep, 0)
    pool.shutdown(wait=False)  # the caller's late close: idempotent no-op


def test_caller_pool_rebuilt_on_crash_and_every_pool_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``pool=`` + ``crash@1``: the first pool loss closes the CALLER's pool,
    the executor rebuilds internally and adopts the rebuilt pool, the batch
    completes in order, and every pool created along the way is closed."""
    created: list[ProcessPoolExecutor] = []
    real_spawn_pool = tts_parallel._spawn_pool

    def _spying_spawn_pool(initargs: tuple[Any, ...], workers: int) -> ProcessPoolExecutor:
        rebuilt = real_spawn_pool(initargs, workers)
        created.append(rebuilt)
        return rebuilt

    monkeypatch.setattr(tts_parallel, "_spawn_pool", _spying_spawn_pool)
    monkeypatch.setenv(FAULT_ENV, "crash@1")
    runs = [_audio_run(0, 0.25), _audio_run(1, 0.5), _audio_run(2, 0.75)]
    done: list[tuple[int, int]] = []
    pool = create_parallel_pool(_spawn_cache_kwargs(), ["english"], workers=1)

    chunks = list(
        tts_run_parallel(
            runs,
            _spawn_cache_kwargs(),
            workers=1,
            window=2,
            pool=pool,
            on_run_done=_collector(done),
        )
    )

    # Run 1 (the poison run) silenced at _MAX_LOSSES; the rest real, in order.
    assert len(chunks) == _HEAD_CHUNKS + 1
    head_audio = np.concatenate(chunks[:_HEAD_CHUNKS])
    assert [float(_parts(audio)[0][0]) for audio in [head_audio, chunks[_HEAD_CHUNKS]]] == [
        0.25,
        0.75,
    ]
    assert done == [(0, _RUN_SAMPLES), (1, 0), (2, _RUN_SAMPLES)]
    assert created  # the executor really rebuilt internally after the loss
    for closed_pool in [pool, *created]:
        with pytest.raises(RuntimeError):  # each pool was closed by the executor
            closed_pool.submit(time.sleep, 0)
        closed_pool.shutdown(wait=False)  # late close: idempotent no-op


def test_create_parallel_pool_returns_a_usable_closeable_pool() -> None:
    """``create_parallel_pool`` smoke: a spawn pool that actually executes an
    executor job (initializer pre-warmed the fake loader in the worker) and
    can be closed."""
    pool = create_parallel_pool(_spawn_cache_kwargs(), ["english"], workers=1)
    try:
        job = _Job(1, "  chunk 1  ", {"value": 0.5}, "english", 0.0, None)
        status, audio = pool.submit(_worker_synthesize, job).result(timeout=60)

        assert status == "ok"
        assert float(_parts(np.asarray(audio))[0][0]) == 0.5  # the fake model ran in the worker
    finally:
        pool.shutdown(wait=False)  # closeable
    with pytest.raises(RuntimeError):
        pool.submit(time.sleep, 0)  # closed: no further submits
