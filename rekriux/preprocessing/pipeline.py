"""Run construction: the preprocessing pipeline (T10).

``build_runs`` turns one user text into the ordered ``Run`` list the
streaming synthesizer consumes, in a single left-to-right pass per chunk:

1. The text is chunked with the T9 paragraph chunker (``max_chars=120``
   default; clause-aware for overlong sentences; never crosses a
   ``\\n\\n`` paragraph boundary).
2. One shared ``MarkerResolver`` (and one shared ``ModelCache``) is
   driven by the scanned events of every chunk, so voice/style/language
   state persists across chunks (R7, R18).
3. Every ``<|pause:MS|>`` inside a text run (the scanner keeps the pause
   tag literal, so it arrives inside a ``TextEvent``) closes the current
   audio buffer and becomes a ``Run("pause", …)`` with G10 value
   semantics (``parse_pause_ms``).
4. The remaining fragments are processed per segment in G12 order:
   ``normalize`` (only when the normalizer gate is on) -> ``apply_emoji``
   -> ``expand``.
5. Before a marker or newline that CHANGES the resolved state, the
   accumulated buffer is flushed as an audio run under the PREVIOUS state,
   so one run never carries two states (R18). A newline whose style revert
   changes the state is flushed the same way and its ``"\\n"`` starts the
   NEW run; otherwise the ``"\\n"`` stays inside the current run (runs are
   never pre-split at a single newline, R3).
6. At a chunk end (or before a pause) a buffer that is empty or
   whitespace-only after processing is dropped (G9: an emoji-only chunk
   under ``strip`` vanishes — it never becomes an empty ``Run`` or a
   ``ValueError``); a kept buffer is wrapped in double spaces
   (``"  " + text + "  "``) (G5). Pause runs are never wrapped.

``build_runs`` never raises on voice/model/index failures: the resolver
degrades to the built-in state and unknown markers stay literal (G6, G13).
A caller-provided ``VoicePackIndex`` is used as-is and never re-scanned;
only ``<|rescan|>`` reloads it (D9). ``numbers:spell`` is a v1 no-op (D12/
R22): it logs one warning per process and performs no conversion.
``pocket_tts`` is not imported at module level, so importing this module
stays light.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from pocket_tts_stream import paths
from pocket_tts_stream.model_cache import ModelCache
from pocket_tts_stream.state import Run, VoicePackIndex
from preprocessing.chunker import chunk
from preprocessing.emoji import apply_emoji
from preprocessing.expand import expand
from preprocessing.markers import (
    MarkerEvent,
    MarkerResolver,
    MarkerState,
    NewlineEvent,
    scan_markers,
)
from preprocessing.normalizer import normalize
from preprocessing.pause import ellipsis_to_pause, parse_pause_ms

__all__ = ["build_runs"]

logger = logging.getLogger(__name__)

#: ``<|pause|>`` / ``<|pause:MS|>``: the group is the MS payload (``None``
#: for the bare marker). The scanner keeps these literal, so the pipeline
#: splits them out of text runs after scanning.
_PAUSE_RE = re.compile(r"<\|pause(?::([^|]*))?\|>")

_warned_numbers_spell = False


def _maybe_warn_numbers_spell(state: MarkerState) -> None:
    """D12/R22: ``numbers:spell`` is a v1 no-op; say so once per process."""
    global _warned_numbers_spell
    if state.numbers_spell and not _warned_numbers_spell:
        _warned_numbers_spell = True
        logger.warning("numbers:spell is not implemented in v1")


def _process(fragment: str, state: MarkerState) -> str:
    """G12: normalize (when on) -> emoji -> expand, in that order."""
    if not fragment:
        return ""
    if state.normalize_on:
        fragment = normalize(fragment)
    fragment = apply_emoji(fragment, state.emoji_mode)
    return expand(fragment, state.active_language, enabled=state.expand_on)


def _flush(runs: list[Run], buffer: str, state: MarkerState) -> None:
    """Emit the buffer as an audio run attributed to ``state``.

    G9: an empty / whitespace-only buffer is dropped (never a ``Run``);
    G5: a kept buffer is wrapped in double spaces.
    """
    if not buffer.strip():
        return
    runs.append(
        Run(
            "audio",
            state.active_language,
            state.active_state,
            state.current_voice_id,
            state.active_style,
            "  " + buffer + "  ",
            None,
        )
    )


def build_runs(
    text: str,
    default_voice: str | None,
    default_style: str | None,
    default_language: str,
    voices_dir: Path | str | None,
    expand_contractions: bool,
    model_cache: ModelCache,
    voicepack_index: VoicePackIndex | None,
    emoji_mode: str = "describe",
    normalize_on: bool = True,
    numbers_spell: bool = False,
    *,
    chunk_mode: str = "paragraph",
    max_chars: int = 120,
    ellipsis_pause: bool = True,
) -> list[Run]:
    """Build the ordered ``Run`` list for ``text`` (see the module docstring).

    ``default_style`` seeds the initial style; like any style it reverts to
    the voice's base at the first ``\\n`` (D5). ``voices_dir`` (``None`` ->
    ``paths.VOICES_ROOT``) roots a fresh ``VoicePackIndex`` only when
    ``voicepack_index`` is ``None``; a provided index is used as-is and
    scanned by nothing but ``<|rescan|>`` (D9).

    ``ellipsis_pause`` (default ``True``) converts a run of ``…`` (U+2026,
    any length) or 2+ ASCII dots in the raw text to a ``<|pause|>`` marker
    per chunk, BEFORE marker scanning (convert -> scan -> split), so the
    dots surface as a real pause run of ``DEFAULT_PAUSE_MS`` (250 ms);
    well-formed ``<|...|>`` marker spans are re-joined verbatim and single
    dots stay literal. ``ellipsis_pause=False`` keeps the dots literal
    (no pause is injected).
    """
    if not text.strip():
        return []
    index = voicepack_index
    if index is None:
        root = Path(voices_dir) if voices_dir is not None else paths.VOICES_ROOT
        index = VoicePackIndex(root)
        index.scan()
    resolver = MarkerResolver(
        model_cache,
        index,
        default_language=default_language,
        default_voice=default_voice,
        default_style=default_style,
        emoji_mode=emoji_mode,
        expand_on=expand_contractions,
        normalize_on=normalize_on,
        numbers_spell=numbers_spell,
    )
    state = resolver.state
    _maybe_warn_numbers_spell(state)
    runs: list[Run] = []
    buffer = ""
    for chunk_text in chunk(text, mode=chunk_mode, max_chars=max_chars):
        if ellipsis_pause:
            chunk_text = ellipsis_to_pause(chunk_text)
        for event in scan_markers(chunk_text):
            if isinstance(event, (MarkerEvent, NewlineEvent)):
                before = state
                state = resolver.apply(event)
                if state.active_state is not before.active_state:
                    _flush(runs, buffer, before)
                    buffer = ""
                if isinstance(event, NewlineEvent):
                    buffer += "\n"
                _maybe_warn_numbers_spell(state)
            else:
                state = resolver.apply(event)
                parts = _PAUSE_RE.split(event.text)
                for i in range(0, len(parts) - 1, 2):
                    buffer += _process(parts[i], state)
                    _flush(runs, buffer, state)
                    buffer = ""
                    runs.append(
                        Run(
                            "pause",
                            state.active_language,
                            None,
                            None,
                            None,
                            "",
                            parse_pause_ms(parts[i + 1]),
                        )
                    )
                if parts[-1]:
                    buffer += _process(parts[-1], state)
        _flush(runs, buffer, state)
        buffer = ""
    return runs
