"""Lazy LRU cache for multilingual pocket-tts models.

Holds TTS model instances keyed by resolved language name, with an LRU cap
(`max_models`) and idle-time eviction (`idle_time`). Eviction is LAZY: it happens
inside `get()` under a cache-level lock, never on a background thread (G7:
pocket-tts is not thread-safe). The lock also guarantees that two concurrent
`get()` calls for the same language load the model exactly once.

`TTSModel` is imported lazily (inside `_load`) so importing this module has no
heavy side effects. The `DEFAULT_*` constants mirror `pocket_tts.default_parameters`
of the pocket-tts release in use (unpinned in pyproject); re-sync them when the
resolved version changes.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypedDict

__all__ = [
    "DEFAULT_EOS_THRESHOLD",
    "DEFAULT_NOISE_CLAMP",
    "DEFAULT_SAMPLER_DECODE_STEPS",
    "KNOWN_LANGUAGES",
    "LANGUAGE_MAP",
    "ModelCache",
    "ModelLoadError",
]

logger = logging.getLogger(__name__)

#: Marker attribute set on ``huggingface_hub`` once the offline-first wrapper
#: is installed (keeps the install idempotent across imports and calls).
_HF_OFFLINE_PATCH_ATTR = "_rekriux_offline_first_installed"


def _install_offline_first_hf_download() -> None:
    """Route ``hf_hub_download`` through the local cache first.

    Upstream ``hf_hub_download`` hits the network on every call — even for a
    fully cached file — to check whether a newer revision exists. With a warm
    cache that check is pure latency (and fails offline). The wrapper tries
    ``local_files_only=True`` first and falls back to the normal network
    download only on a cache miss, so first-time downloads still work with no
    manual ``HF_HUB_OFFLINE=1`` toggle. Explicit caller intent
    (``local_files_only`` / ``force_download`` / ``local_dir`` / ``dry_run``)
    is always respected verbatim.
    """

    try:
        import huggingface_hub
    except ImportError:
        return
    if getattr(huggingface_hub, _HF_OFFLINE_PATCH_ATTR, False):
        return
    orig = huggingface_hub.hf_hub_download

    def _offline_first(*args: Any, **kwargs: Any) -> Any:
        if (
            kwargs.get("local_files_only")
            or kwargs.get("force_download")
            or kwargs.get("local_dir") is not None
            or kwargs.get("dry_run")
        ):
            return orig(*args, **kwargs)
        try:
            kwargs["local_files_only"] = True
            return orig(*args, **kwargs)
        except Exception:  # noqa: BLE001 - any local-only miss falls back to network
            kwargs["local_files_only"] = False
            return orig(*args, **kwargs)

    huggingface_hub.hf_hub_download = _offline_first  # type: ignore[method-assign]
    # ``pocket_tts`` binds the symbol by value
    # (``from huggingface_hub import hf_hub_download``), so rebind any
    # already-imported reference to the same wrapper.
    try:
        import sys

        for mod_name in ("pocket_tts.utils.utils",):
            mod = sys.modules.get(mod_name)
            if mod is not None and getattr(mod, "hf_hub_download", None) is orig:
                mod.hf_hub_download = _offline_first  # type: ignore[attr-defined]
    except Exception:
        logger.debug("offline-first HF rebind skipped", exc_info=True)
    setattr(huggingface_hub, _HF_OFFLINE_PATCH_ATTR, True)


try:
    _install_offline_first_hf_download()
except Exception:
    logger.debug("offline-first HF patch install deferred to first load", exc_info=True)

# Mirrors pocket_tts.default_parameters (pocket-tts 3.0.2, resolved by uv).
# Re-declared rather than imported: importing pocket_tts pulls in torch, and this
# module must stay import-light.
DEFAULT_SAMPLER_DECODE_STEPS: int = 1
DEFAULT_NOISE_CLAMP: float | int | None = None
DEFAULT_EOS_THRESHOLD: float = -4.0

#: Short code -> pocket-tts language name (aligned with pipecat's LANGUAGE_MAP).
LANGUAGE_MAP: dict[str, str] = {
    "en": "english",
    "fr": "french_24l",
    "de": "german_24l",
    "es": "spanish_24l",
    "it": "italian",
    "pt": "portuguese",
}

#: Full language names accepted by TTSModel.load_model (pocket-tts 3.0.2).
#: Codes in this set pass through unchanged.
KNOWN_LANGUAGES: frozenset[str] = frozenset(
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

#: Exceptions a model load may raise for a recoverable failure (G11).
_LOAD_ERRORS = (FileNotFoundError, ValueError, RuntimeError, OSError, NotImplementedError)


class ModelLoadError(Exception):
    """A TTS model could not be loaded for the requested language.

    `reason` carries a clear one-line message including the original error.
    Callers should map this to keep-previous-language (G11), never surface a
    raw traceback to the stream.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(slots=True)
class _ModelEntry:
    """A cached model plus the monotonic timestamp of its last use."""

    model: object
    last_use: float


class _GenerationKwargs(TypedDict):
    """Generation parameters always passed to the loader (`TTSModel.load_model` subset).

    `temp` is deliberately not a member: it is omitted when unset so
    pocket-tts' own default applies.
    """

    sampler_decode_steps: int
    noise_clamp: float | None
    eos_threshold: float
    quantize: bool


class ModelCache:
    """LRU cache of pocket-tts TTS models, keyed by resolved language name.

    A model is loaded on first `get()` for its language and the same instance
    is returned until it is evicted. Eviction is LAZY — performed inside
    `get()` under a cache-level `threading.Lock`, never on a background thread
    (G7: pocket-tts is not thread-safe):

    - entries idle for longer than `idle_time` are dropped,
    - while the cache would exceed `max_models`, the least-recently-used entry
      is dropped,
    - the entry being returned is never evicted,
    - a dropped model object is `del`-ed (no lingering references).

    `get(code)` resolves `code` via `LANGUAGE_MAP` (short code) or
    `KNOWN_LANGUAGES` (full name pass-through). An unknown code does NOT raise:
    it logs an ERROR and returns the most-recently-used model, or `None` if the
    cache is empty (keep-previous-language, R17). A load failure raises
    `ModelLoadError` (G11) and the failed language is not cached.

    The lock is held for the entire `get()` — including the (potentially slow)
    load — so concurrent `get()` calls for the same language load the model
    exactly once and model lifecycle access stays serialized (G7). Do not call
    `ModelCache` methods from inside a loader callback (deadlock).

    `temp=None` means "not specified": the `temp` keyword is omitted from the
    loader call so pocket-tts' own default applies.
    """

    def __init__(
        self,
        max_models: int = 4,
        idle_time: float = 300.0,
        *,
        temp: float | None = None,
        sampler_decode_steps: int = DEFAULT_SAMPLER_DECODE_STEPS,
        noise_clamp: float | None = DEFAULT_NOISE_CLAMP,
        eos_threshold: float = DEFAULT_EOS_THRESHOLD,
        quantize: bool = False,
        loader: Callable[..., object] | None = None,
        now: Callable[[], float] | None = None,
    ) -> None:
        self._max_models = max_models
        self._idle_time = idle_time
        self._temp = temp
        self._sampler_decode_steps = sampler_decode_steps
        self._noise_clamp = noise_clamp
        self._eos_threshold = eos_threshold
        self._quantize = quantize
        self._loader = loader
        self._now = now if now is not None else time.monotonic
        self._lock = threading.Lock()
        self._entries: dict[str, _ModelEntry] = {}

    @property
    def models(self) -> dict[str, object]:
        """Snapshot of loaded models: resolved language name -> model object."""
        with self._lock:
            return {lang: entry.model for lang, entry in self._entries.items()}

    def get(self, code: str) -> object | None:
        """Return the model for `code`, loading it on first use.

        A short code from `LANGUAGE_MAP` maps to its full name; a full name from
        `KNOWN_LANGUAGES` passes through; anything else is unknown.

        Unknown code: does NOT raise — logs an ERROR and returns the
        most-recently-used model, or `None` if the cache is empty
        (keep-previous-language, R17).

        Load failure (G11): raises `ModelLoadError` with a one-line `reason`
        including the original error; the failed language is not cached.
        """
        with self._lock:
            now = self._now()
            language = self._resolve(code)
            if language is None:
                previous = self._most_recently_used()
                if previous is None:
                    logger.error("unknown language code %r; no previous language available", code)
                    return None
                logger.error(
                    "unknown language code %r; keeping previous language %r", code, previous
                )
                return self._entries[previous].model

            entry = self._entries.get(language)
            if entry is not None and now - entry.last_use <= self._idle_time:
                entry.last_use = now
                self._evict(protected=language, free_slots=0, now=now)
                return entry.model

            # Miss, or the cached entry is idle-stale: drop it and reload.
            self._evict(protected=None, free_slots=1, now=now)
            try:
                model = self._load(language)
            except _LOAD_ERRORS as exc:
                reason = (
                    f"loading model for language {language!r} "
                    f"failed ({exc.__class__.__name__}): {exc}"
                )
                logger.error("%s", reason)
                raise ModelLoadError(reason) from exc
            self._entries[language] = _ModelEntry(model=model, last_use=now)
            return model

    def _generation_kwargs(self) -> _GenerationKwargs:
        """Keywords always passed to the loader, identical for both loaders."""
        return {
            "sampler_decode_steps": self._sampler_decode_steps,
            "noise_clamp": self._noise_clamp,
            "eos_threshold": self._eos_threshold,
            "quantize": self._quantize,
        }

    def _load(self, language: str) -> object:
        """Load the model for `language` via the injected loader or TTSModel.load_model.

        `temp=None` is omitted from the call so pocket-tts' own default applies;
        an explicit value is always passed.
        """
        if self._loader is not None:
            if self._temp is None:
                return self._loader(language=language, **self._generation_kwargs())
            return self._loader(language=language, temp=self._temp, **self._generation_kwargs())
        # Lazy import: pocket_tts pulls in torch; keep module import light.
        # Ensure the offline-first wrapper is active before pocket_tts binds
        # hf_hub_download (first import wins via the huggingface_hub attribute).
        _install_offline_first_hf_download()
        from pocket_tts import TTSModel

        if self._temp is None:
            return TTSModel.load_model(language=language, **self._generation_kwargs())
        return TTSModel.load_model(language=language, temp=self._temp, **self._generation_kwargs())

    def _evict(self, *, protected: str | None, free_slots: int, now: float) -> None:
        """Drop idle entries, then LRU entries, until there is room for `free_slots`."""
        stale = [
            lang
            for lang, entry in self._entries.items()
            if lang is not protected and now - entry.last_use > self._idle_time
        ]
        for lang in stale:
            model = self._entries.pop(lang)
            del model
        while len(self._entries) + free_slots > self._max_models:
            victim = self._least_recently_used(protected)
            if victim is None:
                break
            model = self._entries.pop(victim)
            del model

    def _least_recently_used(self, protected: str | None) -> str | None:
        """Language of the least-recently-used entry, or None if only `protected` remains."""
        candidates = [lang for lang in self._entries if lang is not protected]
        if not candidates:
            return None
        return min(candidates, key=lambda lang: (self._entries[lang].last_use, lang))

    def _most_recently_used(self) -> str | None:
        """Language of the most-recently-used entry, or None if the cache is empty."""
        if not self._entries:
            return None
        return max(self._entries, key=lambda lang: self._entries[lang].last_use)

    @staticmethod
    def _resolve(code: str) -> str | None:
        """Map a short code to its full name, pass a known full name through, else None."""
        if code in LANGUAGE_MAP:
            return LANGUAGE_MAP[code]
        if code in KNOWN_LANGUAGES:
            return code
        return None
