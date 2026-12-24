"""Tests for pocket_tts_stream.model_cache — T3 (REQ R17, GUARD G7/G11).

Fake loader only: no network, no real model download, no pocket_tts import.
"""

from __future__ import annotations

import logging
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

# The repo is a virtual (unpacked) uv project until T12 adds a build-system, so the
# project root is not on sys.path when the bare `pytest` script runs. Add it before
# importing the package under test. (T17's conftest / T12's install will supersede
# this; the guard makes it harmless either way.)
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from pocket_tts_stream.model_cache import (
    _HF_OFFLINE_PATCH_ATTR,
    KNOWN_LANGUAGES,
    LANGUAGE_MAP,
    ModelCache,
    ModelLoadError,
    _install_offline_first_hf_download,
)

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _Sentinel:
    """Stand-in for a loaded TTS model; object identity distinguishes load generations."""

    def __init__(self, tag: str) -> None:
        self.tag = tag

    def __repr__(self) -> str:
        return f"Sentinel({self.tag!r})"


class _FakeLoader:
    """Stand-in for TTSModel.load_model: records every call, returns a fresh sentinel."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs: object) -> _Sentinel:
        self.calls.append(dict(kwargs))
        return _Sentinel(f"{kwargs['language']}#{len(self.calls)}")


class _FailingLoader:
    """Loader that always raises the given exception (records calls for assertions)."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs: object) -> _Sentinel:
        self.calls.append(dict(kwargs))
        raise self._exc


def _make_cache(
    max_models: int = 4, idle_time: float = 300.0
) -> tuple[ModelCache, _FakeLoader, list[float]]:
    clock = [0.0]
    loader = _FakeLoader()
    cache = ModelCache(max_models, idle_time, loader=loader, now=lambda: clock[0])
    return cache, loader, clock


# ---------------------------------------------------------------------------
# Language maps (R17 / R18 — alignment with pocket-tts 3.0.2 and pipecat)
# ---------------------------------------------------------------------------


def test_language_maps_pinned() -> None:
    assert LANGUAGE_MAP == {
        "en": "english",
        "fr": "french_24l",
        "de": "german_24l",
        "es": "spanish_24l",
        "it": "italian",
        "pt": "portuguese",
    }
    assert KNOWN_LANGUAGES == frozenset(
        {
            "english_2026-01",
            "english_2026-04",
            "english_2026-04_24l",
            "english",
            "french_24l",
            "german_24l",
            "portuguese",
            "italian",
            "spanish_24l",
        }
    )
    # every mapped short code must resolve to a name pocket-tts accepts
    assert set(LANGUAGE_MAP.values()) <= KNOWN_LANGUAGES


# ---------------------------------------------------------------------------
# [a] LRU reuse — one load per language
# ---------------------------------------------------------------------------


def test_get_caches_per_language_and_passes_gen_params() -> None:
    cache, loader, _ = _make_cache()

    en1 = cache.get("en")
    assert isinstance(en1, _Sentinel)
    fr = cache.get("fr")
    en2 = cache.get("en")

    # AC [a]: EN loaded exactly once across three gets
    assert len(loader.calls) == 2
    assert en2 is en1
    assert fr is not en1
    # R18: each model was loaded for its own resolved language
    assert [c["language"] for c in loader.calls] == ["english", "french_24l"]
    # D14: generation parameters pass through verbatim (temp=None is omitted
    # so pocket-tts' own default applies)
    for call in loader.calls:
        assert call["sampler_decode_steps"] == 1
        assert call["noise_clamp"] is None
        assert call["eos_threshold"] == -4.0
        assert call["quantize"] is False
        assert "temp" not in call


# ---------------------------------------------------------------------------
# [b] LRU cap eviction
# ---------------------------------------------------------------------------


def test_lru_cap_evicts_oldest() -> None:
    cache, loader, _ = _make_cache(max_models=2)

    cache.get("en")
    cache.get("fr")
    cache.get("de")

    # 3 loads; the LRU entry (en) was evicted to make room
    assert len(loader.calls) == 3
    assert set(cache.models) == {"french_24l", "german_24l"}
    # the evicted language loads again on next use; with all entries the same
    # age, the LRU tie breaks on the language name ("french_24l" < "german_24l")
    cache.get("en")
    assert len(loader.calls) == 4
    assert set(cache.models) == {"german_24l", "english"}


# ---------------------------------------------------------------------------
# [c] unknown code — keep previous language, never raise
# ---------------------------------------------------------------------------


def test_unknown_code_keeps_previous_language(caplog: pytest.LogCaptureFixture) -> None:
    cache, loader, _ = _make_cache()

    with caplog.at_level(logging.ERROR):
        assert cache.get("zz") is None
    messages = [r.getMessage() for r in caplog.records]
    assert any("unknown language code 'zz'" in m for m in messages)
    assert loader.calls == []  # no model was loaded for the unknown code

    en = cache.get("en")
    with caplog.at_level(logging.ERROR):
        assert cache.get("zz") is en  # identity of the most-recently-used model
    messages = [r.getMessage() for r in caplog.records]
    assert any("keeping previous language 'english'" in m for m in messages)
    assert len(loader.calls) == 1  # still only the EN load


# ---------------------------------------------------------------------------
# [d] concurrent gets — exactly one load (cache-level lock)
# ---------------------------------------------------------------------------


def test_concurrent_gets_load_exactly_once() -> None:
    cache, loader, _ = _make_cache()

    barrier = threading.Barrier(2)
    results: list[_Sentinel] = []
    results_lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        model = cache.get("fr")
        assert isinstance(model, _Sentinel)
        with results_lock:
            results.append(model)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(loader.calls) == 1
    assert results[0] is results[1]


# ---------------------------------------------------------------------------
# [e] load failures map to typed ModelLoadError (G11), never a raw traceback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "tag"),
    [
        (FileNotFoundError("tts_b6369a24.safetensors: not found"), "FileNotFoundError"),
        (ValueError("only a larger 24-layer model is available for French"), "ValueError"),
        (RuntimeError("mimi decoder blew up"), "RuntimeError"),
        (OSError("no space left on device"), "OSError"),
        (NotImplementedError("quantize=True is CPU-only"), "NotImplementedError"),
    ],
)
def test_load_failure_maps_to_model_load_error(
    caplog: pytest.LogCaptureFixture, exc: Exception, tag: str
) -> None:
    loader = _FailingLoader(exc)
    cache = ModelCache(loader=loader, now=lambda: 0.0)

    with caplog.at_level(logging.ERROR), pytest.raises(ModelLoadError) as err_info:
        cache.get("fr")

    reason = err_info.value.reason
    assert str(exc) in reason
    assert "french_24l" in reason
    assert tag in reason
    # the failure is logged, and nothing is cached
    assert any(str(exc) in r.getMessage() for r in caplog.records)
    assert cache.models == {}
    # a later retry is allowed (cache still empty)
    with pytest.raises(ModelLoadError):
        cache.get("fr")
    assert loader.calls and all(c["language"] == "french_24l" for c in loader.calls)


# ---------------------------------------------------------------------------
# idle-time eviction (injected clock)
# ---------------------------------------------------------------------------


def test_idle_eviction_reloads_stale_language() -> None:
    cache, loader, clock = _make_cache(idle_time=0.05)

    en1 = cache.get("en")  # t = 0.0
    cache.get("fr")  # t = 0.0
    assert len(loader.calls) == 2

    clock[0] = 0.1  # advance 0.1s: both entries are now idle (0.1 > 0.05)
    en2 = cache.get("en")

    assert en2 is not en1  # stale EN was dropped and reloaded
    assert len(loader.calls) == 3
    assert "french_24l" not in cache.models  # FR was idle-evicted too


def test_returned_entry_is_never_evicted() -> None:
    cache, loader, clock = _make_cache(idle_time=0.1)

    cache.get("en")  # t = 0.0
    clock[0] = 0.05
    fr = cache.get("fr")  # en age 0.05 <= 0.1, still fresh
    assert len(loader.calls) == 2

    clock[0] = 0.15
    # fr is exactly at the idle boundary (0.1 > 0.1 is False) -> fresh hit,
    # returned untouched while the now-stale EN is idle-evicted
    assert cache.get("fr") is fr
    assert "english" not in cache.models
    assert len(loader.calls) == 2


# ---------------------------------------------------------------------------
# offline-first hf_hub_download: cache hit skips the network, miss downloads
# ---------------------------------------------------------------------------


def _reinstall_offline_first(
    monkeypatch: pytest.MonkeyPatch, fake_orig: Callable[..., str]
) -> Callable[..., str]:
    """Point the wrapper at a recording stub and (re)install it."""
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_orig)
    monkeypatch.delattr(huggingface_hub, _HF_OFFLINE_PATCH_ATTR, raising=False)
    _install_offline_first_hf_download()
    wrapped = huggingface_hub.hf_hub_download
    assert callable(wrapped)
    return wrapped


def test_offline_first_cache_hit_skips_network(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def fake_orig(repo_id: str, filename: str, **kwargs: object) -> str:
        seen.append(kwargs.get("local_files_only", False))
        assert kwargs.get("local_files_only") is True  # hit path never touches the net
        return "/cache/hit.safetensors"

    wrapped = _reinstall_offline_first(monkeypatch, fake_orig)
    assert wrapped("kyutai/pocket-tts", "a.safetensors") == "/cache/hit.safetensors"
    assert seen == [True]


def test_offline_first_cache_miss_falls_back_to_network(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def fake_orig(repo_id: str, filename: str, **kwargs: object) -> str:
        seen.append(kwargs.get("local_files_only", False))
        if kwargs.get("local_files_only"):
            raise FileNotFoundError("not cached")
        return "/cache/downloaded.safetensors"

    wrapped = _reinstall_offline_first(monkeypatch, fake_orig)
    assert wrapped("kyutai/pocket-tts", "a.safetensors") == "/cache/downloaded.safetensors"
    assert seen == [True, False]


def test_offline_first_respects_explicit_caller_intent(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def fake_orig(repo_id: str, filename: str, **kwargs: object) -> str:
        seen.append(kwargs.get("local_files_only", False))
        return "/cache/direct.safetensors"

    wrapped = _reinstall_offline_first(monkeypatch, fake_orig)
    # force_download passes straight through without a local-only probe
    assert (
        wrapped("kyutai/pocket-tts", "a.safetensors", force_download=True)
        == "/cache/direct.safetensors"
    )
    assert seen == [False]
