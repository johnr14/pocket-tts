"""Marker scanning and voice/style/language state resolution (T7).

``scan_markers`` makes a single left-to-right pass over ``text`` and yields
``TextEvent``, ``NewlineEvent`` and ``MarkerEvent`` items. Markers never nest
(G1): the payload is any run of non-``|`` characters, so a nested marker such
as ``<|voice:<|set_emoji:strip|>|>`` matches only the inner well-formed
marker; the outer fragments stay literal text.

``MarkerResolver`` consumes that event stream and maintains the state the
T7 spec tracks — ``active_language``, ``current_voice_id``, ``active_style``,
``active_state``, ``emoji_mode``, ``expand_on``, ``normalize_on``,
``numbers_spell`` — resolving markers into pocket-tts model states:

* ``<|voice:N|>``: local index first, then a predefined voice name /
  ``hf://`` URL / file path, else the model's built-in state (D11).
* ``<|style:N|>``: ``<voice>/N_<LANG>`` file, then the ``speaker_<LANG>``
  fallback, else the built-in state.
* ``<|lang:C|>``: switch language and re-derive the current voice under the
  new model (R18); the style resets. An unknown code, or a model that fails
  to load, keeps the previous language (R14, G11, G13).
* a newline reverts the style to the voice's base; the voice persists (D5/R7).

Resolved states are LRU-cached per ``(language, profile)`` with a cap of 16
(R8). On the first load of a local ``.wav``/``.mp3`` voice a ``.safetensors``
sidecar is exported next to the source (same stem and language — never
cross-language) and read back on later loads. Every resolution is wrapped:
failures degrade to the built-in state (or keep the previous state for
``<|lang|>``) and log an ERROR; the resolver never raises (G13). ``pocket_tts``
is imported lazily inside methods so importing this module stays light.
"""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

from pocket_tts_stream.model_cache import KNOWN_LANGUAGES, LANGUAGE_MAP, ModelCache, ModelLoadError
from pocket_tts_stream.state import VoicePackIndex

__all__ = [
    "NEWLINE",
    "Event",
    "MarkerEvent",
    "MarkerResolver",
    "MarkerState",
    "NewlineEvent",
    "TextEvent",
    "scan_markers",
]

logger = logging.getLogger(__name__)

# Markers never nest: the payload is any run of non-``|`` characters (G1).
_MARKER_RE = re.compile(r"<\|[^|]*\|>")

#: Tags that take a value; a known value-tag with an empty value is a bare
#: marker (kept literal + warned once, G13).
_VALUE_TAGS = frozenset(
    {"voice", "style", "lang", "set_emoji", "expansion", "normalizer", "numbers"}
)
#: Tags that take no value.
_NOVALUE_TAGS = frozenset({"rescan"})
#: Recognized tags the scanner deliberately leaves as literal text (never a
#: ``MarkerEvent``, never a G13 warning): ``pause`` is owned by
#: ``preprocessing.pause`` (T10), which splits it out of the text run; value
#: validation is that module's job too (G10).
_LITERAL_TAGS = frozenset({"pause"})

#: Emoji modes ``<|set_emoji:MODE|>`` may set (mirrors T6's ``apply_emoji``).
_EMOJI_MODES = frozenset({"strip", "describe", "keep"})

#: Max voice states held in the resolver's LRU cache (R8, maxsize >= 16).
_MAX_STATES = 16

#: Local extensions eligible for a ``.safetensors`` sidecar (T7/R8).
_SIDECAR_EXTS = frozenset({".wav", ".mp3"})

#: Audio / precomputed extensions a path-like voice value may end with.
_SOURCE_EXTS = (".wav", ".mp3", ".ogg", ".flac", ".safetensors")

#: Mirror of pocket-tts 3.0.2's ``_ORIGINS_OF_PREDEFINED_VOICES`` names —
#: voice names ``get_state_for_audio_prompt`` resolves directly from a
#: precomputed state. Re-sync when the resolved version changes.
_PREDEFINED_VOICES = frozenset(
    {
        "alba",
        "anna",
        "azelma",
        "bill_boerst",
        "caro_davy",
        "charles",
        "cosette",
        "eponine",
        "estelle",
        "eve",
        "fantine",
        "george",
        "giovanni",
        "jane",
        "javert",
        "jean",
        "juergen",
        "lola",
        "marius",
        "mary",
        "michael",
        "paul",
        "peter_yearsley",
        "rafael",
        "stuart_bell",
        "vera",
    }
)

#: Language -> voice-file language code. Voice files are named
#: ``<NAME>_<LANG>.<ext>`` with a short code, so full model names are inverted
#: from T3's ``LANGUAGE_MAP`` (short codes map to themselves); the dated
#: ``english`` variants have no ``LANGUAGE_MAP`` entry and are added here.
_LANG_TO_FILE = {
    **{full: short for short, full in LANGUAGE_MAP.items()},
    "english_2026-01": "en",
    "english_2026-04": "en",
    "english_2026-04_24l": "en",
}


def _lang_to_file(language: str) -> str:
    """Voice-file language code for ``language`` (short codes map to themselves)."""
    return _LANG_TO_FILE.get(language, language)


def _known_language(code: str) -> str | None:
    """Lower-cased ``code`` if it is a known short code or full name, else None."""
    c = code.strip().lower()
    if c in LANGUAGE_MAP or c in KNOWN_LANGUAGES:
        return c
    return None


def _is_source(value: str) -> bool:
    """Whether a voice value is a file path or URL (not a bare voice id)."""
    if value.startswith(("http://", "https://", "hf://")):
        return True
    if value.startswith(("./", "../")) or "/" in value or "\\" in value:
        return True
    return value.lower().endswith(_SOURCE_EXTS)


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TextEvent:
    """A run of text containing no newline (markers already extracted)."""

    text: str


@dataclass(frozen=True, slots=True)
class NewlineEvent:
    """A line break; the style reverts to the voice's base (D5)."""


#: The singleton newline event (the resolver matches on type, sharing is safe).
NEWLINE = NewlineEvent()


@dataclass(frozen=True, slots=True)
class MarkerEvent:
    """One recognised ``<|tag:value|>`` marker.

    ``value`` is ``None`` for value-less tags (``rescan``); ``raw`` is the
    original marker text, so events reconstruct the input byte-identically.
    """

    tag: str
    value: str | None
    raw: str


Event: TypeAlias = TextEvent | NewlineEvent | MarkerEvent


def _emit_text(events: list[Event], chunk: str) -> None:
    """Split ``chunk`` on newlines into ``TextEvent``/``NewlineEvent`` items."""
    if not chunk:
        return
    for i, part in enumerate(chunk.split("\n")):
        if i:
            events.append(NEWLINE)
        if part:
            events.append(TextEvent(part))


_warned_unknown: set[str] = set()


def _warn_unknown(raw: str) -> None:
    """G13: warn at most once per process per distinct unknown/bare marker."""
    if raw not in _warned_unknown:
        _warned_unknown.add(raw)
        logger.warning("unknown or bare marker %r kept as literal text", raw)


def _emit_marker(events: list[Event], raw: str) -> None:
    """Emit a ``MarkerEvent`` for a known marker; pass-through and
    unknown/bare markers stay literal (G1/G13)."""
    payload = raw[2:-2]
    if ":" in payload:
        tag, value = (part.strip() for part in payload.split(":", 1))
    else:
        tag, value = payload.strip(), None
    if tag in _LITERAL_TAGS:
        # Pass-through tag (``pause``): kept literal for its owning module.
        _emit_text(events, raw)
        return
    if tag in _NOVALUE_TAGS:
        # ``rescan`` ignores any (malformed) value; it is never bare.
        events.append(MarkerEvent(tag="rescan", value=None, raw=raw))
        return
    if tag in _VALUE_TAGS and value:
        events.append(MarkerEvent(tag=tag, value=value, raw=raw))
        return
    _warn_unknown(raw)
    _emit_text(events, raw)


def scan_markers(text: str) -> list[Event]:
    """Split ``text`` into events in a single left-to-right pass.

    Well-formed known markers become ``MarkerEvent``; unknown or bare markers
    stay literal text (one warning each, G13); ``\\n`` becomes ``NEWLINE``.
    Joining the events (``text`` / ``"\\n"`` / ``raw``) reproduces the input.
    """
    events: list[Event] = []
    pos = 0
    for match in _MARKER_RE.finditer(text):
        _emit_text(events, text[pos : match.start()])
        _emit_marker(events, match.group(0))
        pos = match.end()
    _emit_text(events, text[pos:])
    return events


# ---------------------------------------------------------------------------
# Resolved voice profile
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Profile:
    """How a (voice, style) request resolves to a state source.

    ``source`` is what ``get_state_for_audio_prompt`` receives (a local path,
    a predefined name, or a URL); ``None`` means the built-in state. ``sidecar``
    is where to export a precomputed state after a first local audio load.
    """

    key: str
    source: Any
    sidecar: Path | None = None


#: The model's own state (``init_states``); the fallback of last resort (D11).
_BUILTIN = _Profile(key="<builtin>", source=None)


def _local_profile(path: Path) -> _Profile:
    sidecar = path.with_suffix(".safetensors") if path.suffix.lower() in _SIDECAR_EXTS else None
    return _Profile(key=str(path), source=path, sidecar=sidecar)


# ---------------------------------------------------------------------------
# Marker state
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MarkerState:
    """Snapshot of the generation state after the last applied event.

    ``active_language`` is the normalised language as given (a short code such
    as ``fr`` or a full name such as ``french_24l``), lower-cased.
    ``active_style`` is the style the ``active_state`` actually carries
    (``None`` = the voice's base); it can differ from the last requested
    ``<|style|>`` value when that style fell back to the base voice.
    ``active_state`` is the pocket-tts model state (a dict of tensors) that
    applies to the next audio run; it is ``None`` only if the very first
    model load failed.
    """

    active_language: str
    current_voice_id: str | None
    active_style: str | None
    active_state: Any | None
    emoji_mode: str = "describe"
    expand_on: bool = False
    normalize_on: bool = True
    numbers_spell: bool = False


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------


class MarkerResolver:
    """Maintains the generation state across a scanned marker event stream.

    Construct with a ``ModelCache``, a (scanned) ``VoicePackIndex`` and the
    default language/voice/style plus initial control flags, then drive with
    :meth:`apply` fed by :func:`scan_markers`. Every call returns the current
    :class:`MarkerState`; T10 uses it to build runs.

    The voice-pack index is not scanned here (T4 is explicit-only, D9): the
    caller scans it at startup; ``<|rescan|>`` re-scans on demand. The voice
    state LRU cache (R8) is owned here. ``pocket_tts`` is imported lazily, so
    construction has no heavy side effects beyond the initial state
    resolution, which may load a model through ``model_cache``.
    """

    def __init__(
        self,
        model_cache: ModelCache,
        voicepack_index: VoicePackIndex,
        *,
        default_language: str,
        default_voice: str | None = None,
        default_style: str | None = None,
        emoji_mode: str = "describe",
        expand_on: bool = False,
        normalize_on: bool = True,
        numbers_spell: bool = False,
    ) -> None:
        self._cache = model_cache
        self._index = voicepack_index
        self._language = default_language.strip().lower()
        self._voice_id = default_voice
        self._style = default_style
        self._emoji_mode = emoji_mode
        self._expand_on = expand_on
        self._normalize_on = normalize_on
        self._numbers_spell = numbers_spell
        self._states: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._active_state: Any = None
        self._active_style: str | None = None
        self._rederive()

    # -- public API ---------------------------------------------------------

    @property
    def state(self) -> MarkerState:
        """The current state snapshot."""
        return self._snapshot()

    def apply(self, event: Event) -> MarkerState:
        """Consume one scanned event, update state, and return the snapshot.

        ``TextEvent`` never changes state; ``NEWLINE`` reverts the style to
        the voice's base (D5); ``MarkerEvent`` dispatches on its tag.
        """
        if isinstance(event, NewlineEvent):
            if self._style is not None:
                self._style = None
                self._rederive()
        elif isinstance(event, MarkerEvent):
            self._dispatch(event)
        return self._snapshot()

    # -- marker dispatch ------------------------------------------------------

    def _dispatch(self, event: MarkerEvent) -> None:
        tag, value = event.tag, event.value
        if tag == "voice":
            self._voice_id = value
            self._style = None
            self._rederive()
        elif tag == "style":
            self._style = value
            self._rederive()
        elif tag == "lang":
            self._change_language(value)
        elif tag == "rescan":
            self._index.reload()
        elif tag == "set_emoji":
            if value in _EMOJI_MODES:
                self._emoji_mode = value
            else:
                logger.warning("unknown emoji mode %r; keeping %r", value, self._emoji_mode)
        elif tag == "expansion":
            if value == "on":
                self._expand_on = True
            elif value == "off":
                self._expand_on = False
            else:
                logger.warning("expansion expects on or off, got %r", value)
        elif tag == "normalizer":
            if value == "on":
                self._normalize_on = True
            elif value == "off":
                self._normalize_on = False
            else:
                logger.warning("normalizer expects on or off, got %r", value)
        elif tag == "numbers":
            if value == "spell":
                self._numbers_spell = True
            elif value == "off":
                self._numbers_spell = False
            else:
                logger.warning("numbers expects spell or off, got %r", value)

    def _change_language(self, code: str | None) -> None:
        """``<|lang:C|>``: switch and re-derive, or keep the previous language."""
        if code is None:
            logger.error("bare <lang> marker; keeping %r", self._language)
            return
        new = _known_language(code)
        if new is None:
            logger.error("unknown language %r in <lang>; keeping %r", code, self._language)
            return
        if new == self._language:
            return
        try:
            self._cache.get(new)
        except ModelLoadError as exc:
            logger.error(
                "loading model for %r failed; keeping %r: %s", new, self._language, exc.reason
            )
            return
        self._language = new
        self._style = None
        self._rederive()

    # -- state resolution ------------------------------------------------------

    def _snapshot(self) -> MarkerState:
        return MarkerState(
            active_language=self._language,
            current_voice_id=self._voice_id,
            active_style=self._active_style,
            active_state=self._active_state,
            emoji_mode=self._emoji_mode,
            expand_on=self._expand_on,
            normalize_on=self._normalize_on,
            numbers_spell=self._numbers_spell,
        )

    def _rederive(self) -> None:
        """(Re)resolve the current (voice, style) under the current language.

        Never raises: a model-load failure keeps the previous state; a voice
        load failure degrades to the built-in state (G6, G11, G13).
        """
        if self._voice_id is None:
            profile, style, reason = _BUILTIN, None, None
        else:
            profile, style, reason = self._profile(self._voice_id, self._style)
        try:
            state = self._load(self._language, profile)
        except ModelLoadError as exc:
            logger.error(
                "model for %s unavailable; keeping previous state: %s", self._language, exc.reason
            )
            return
        # G13: a resolution failure must never escape the marker stream.
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "resolving state for %s failed; keeping previous state: %s", self._language, exc
            )
            return
        if reason is not None:
            logger.error("%s", reason)
        self._active_style = style
        self._active_state = state

    def _profile(self, voice_id: str, style: str | None) -> tuple[_Profile, str | None, str | None]:
        """Resolve (voice, style) to a profile.

        Returns ``(profile, effective_style, error_reason)``. A style request
        never falls back to predefined/path sources: it is the style file, the
        speaker file, or the built-in state (T7). A plain voice falls back
        through predefined names and path/URL sources before the built-in.
        """
        file_lang = _lang_to_file(self._language)
        if style is not None:
            path = self._index.get(voice_id, file_lang, style)
            if path is not None:
                return _local_profile(path), style, None
            path = self._index.get(voice_id, file_lang)
            if path is not None:
                return _local_profile(path), None, None
            return (
                _BUILTIN,
                None,
                f"style {style!r} not found for voice {voice_id!r} in {self._language!r}; using built-in",
            )
        path = self._index.get(voice_id, file_lang)
        if path is not None:
            return _local_profile(path), None, None
        if voice_id in _PREDEFINED_VOICES or _is_source(voice_id):
            return _Profile(key=voice_id, source=voice_id), None, None
        return _BUILTIN, None, f"unknown voice {voice_id!r} in {self._language!r}; using built-in"

    def _load(self, language: str, profile: _Profile) -> Any:
        """Load (or fetch from the LRU) the state for ``profile`` under ``language``.

        Raises ``ModelLoadError`` only when the language's model itself cannot
        be loaded (the caller keeps the previous state). Voice-state load
        failures degrade to the built-in state and are NOT cached, so a retry
        re-attempts the voice.
        """
        model = self._cache.get(language)
        if model is None:
            raise ModelLoadError(f"no model available for language {language!r}")
        # A TTSModel instance (or a test fake). ``ModelCache`` types its models
        # as ``object`` (it must not import pocket_tts), so the method calls
        # below widen it here — the same boundary T6 handles with ``Any``.
        tts_model: Any = model
        key = (language, profile.key)
        cached = self._states.get(key)
        if cached is not None:
            self._states.move_to_end(key)
            return cached
        if profile.source is None:
            state = self._builtin(model)
            self._remember(key, state)
            return state
        # Voice-ref clip hook. A URL ``str`` source is resolved to its cached
        # local file first (upstream's own later call then never re-downloads);
        # a download failure keeps the original URL so G13 below degrades as
        # before. Long local refs are clipped at a silence and handed off as a
        # temp Path (upstream's decode+resample only runs for a Path input),
        # deleted in ``finally`` after conditioning.
        from preprocessing.voice_clip import _URL_PREFIXES, maybe_clip_source, warn_clipped

        clipped: Any = profile.source
        clip_info = None
        if isinstance(clipped, str) and clipped.startswith(_URL_PREFIXES):
            from pocket_tts.utils.utils import download_if_necessary

            try:
                local = download_if_necessary(clipped)
            except Exception:  # noqa: BLE001 — G13 below owns the failure
                local = None
            if local is not None:
                clipped, clip_info = maybe_clip_source(local)
        else:
            clipped, clip_info = maybe_clip_source(clipped)
        if clip_info is not None:
            warn_clipped(profile.source, clip_info.orig_n, clip_info.clip_n, clip_info.sr)
        # G13: a voice load failure degrades to the built-in state, never raises.
        try:
            state = tts_model.get_state_for_audio_prompt(clipped)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "loading voice state %r for %s failed; using built-in: %s",
                profile.key,
                language,
                exc,
            )
            return self._builtin(tts_model)
        finally:
            if clip_info is not None:
                import contextlib

                with contextlib.suppress(OSError):
                    Path(clipped).unlink(missing_ok=True)
        if profile.sidecar is not None and not profile.sidecar.exists():
            self._export_sidecar(profile, state)
        self._remember(key, state)
        return state

    def _builtin(self, model: Any) -> Any:
        """The model's built-in state (D11). G6: never ``get_state_for_audio_prompt(None)``."""
        from pocket_tts.modules.stateful_module import init_states

        return init_states(model.flow_lm, batch_size=1, sequence_length=1)

    def _export_sidecar(self, profile: _Profile, state: Any) -> None:
        """Export a ``.safetensors`` sidecar next to a freshly loaded local voice."""
        sidecar = profile.sidecar
        if sidecar is None:
            return
        # G13: a sidecar export failure is non-fatal — the state is already loaded.
        try:
            from pocket_tts import export_model_state

            export_model_state(state, sidecar)
        except Exception as exc:  # noqa: BLE001
            logger.error("could not export sidecar %s: %s", sidecar, exc)

    def _remember(self, key: tuple[str, str], state: Any) -> None:
        self._states[key] = state
        if len(self._states) > _MAX_STATES:
            self._states.popitem(last=False)
