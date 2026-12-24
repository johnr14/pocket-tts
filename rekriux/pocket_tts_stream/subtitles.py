"""Incremental SRT / WebVTT subtitle writers (pure side channel).

``SubtitleWriter`` consumes ``(run index, sample count)`` pairs in stream
order (``open`` → ``run_done``* → ``finish``) and writes caption files in
lockstep with the audio: every cue is written and flushed the moment its
run's audio completes, so a cancelled or crashed run still leaves a
complete, valid file. It never mutates a ``Run`` or any audio sample.

Two formats (``kind``): ``srt`` (plain text cues, 1-based sequential ids,
comma-separated timestamps) and ``vtt`` (WebVTT 2018 REC: the cue id on its
own line before the timing line, ``<v>``/``<c>`` element pairs in balanced
form, ``NOTE`` metadata in the header). Two cue granularities (``mode``):
``chunk`` (one cue per audio run, id = the run index in vtt) and
``continuous`` (a single cue spanning all completed audio, finalized by
``finish``).

Run text is sanitized before writing: residual ``<[^>]*>`` fragments are
stripped and runs of spaces collapsed, so user text can never inject
markup into the caption file.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from pocket_tts_stream.paths import DEFAULT_SINK_RATE
from pocket_tts_stream.state import Run

logger = logging.getLogger(__name__)

_SUBTITLE_KINDS = frozenset({"srt", "vtt"})
_CUE_MODES = frozenset({"chunk", "continuous"})
#: Residual markup of any shape; stripped before writing so that user text
#: can never become a tag in the caption file.
_STRIP_MARKUP = re.compile(r"<[^>]*>")


@dataclass(frozen=True)
class Cue:
    """One caption cue; ``id`` is its index line (``None`` = no id line)."""

    id: int | None
    start_s: float
    end_s: float
    text: str
    speaker: str | None
    style: str | None


@dataclass(frozen=True)
class _RunInfo:
    """Per-run display data, precomputed once in ``SubtitleWriter.__init__``."""

    is_audio: bool
    sanitized: str
    speaker: str | None
    style: str | None


def format_timestamp(seconds: float, sep: str) -> str:
    """Render ``seconds`` as ``HH:MM:SS{sep}mmm`` (negative values clamp to 0)."""
    total_ms = round(max(seconds, 0.0) * 1000)
    h, rem = divmod(total_ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _display_speaker(voice_id: str | None) -> str | None:
    """A display-safe voice name, else the generic ``speaker``, else ``None``.

    Names that are empty, contain ``/`` or ``://``, or run over 32 chars
    would render as paths/URLs or break the ``<v>`` element, so they
    degrade to the neutral label instead of being shown verbatim.
    """
    if not voice_id:
        return None
    if "/" in voice_id or "://" in voice_id or len(voice_id) > 32:
        return "speaker"
    return voice_id


class SubtitleWriter:
    """Writes one caption file in lockstep with the audio stream.

    Lifecycle: ``open(path)`` → ``run_done(index, samples)`` per run in
    stream order → ``finish()`` (idempotent). A ``run_done`` after
    ``finish`` is a no-op, so an interrupted run still leaves a complete,
    valid file.
    """

    def __init__(
        self,
        *,
        kind: str,
        mode: str,
        runs: Sequence[Run],
        language: str | None,
        voice: str | None,
        seed: int | None,
    ) -> None:
        if kind not in _SUBTITLE_KINDS:
            raise ValueError(f"kind must be 'srt' or 'vtt', got {kind!r}")
        if mode not in _CUE_MODES:
            raise ValueError(f"mode must be 'chunk' or 'continuous', got {mode!r}")
        self._kind = kind
        self._mode = mode
        self._language = language
        self._voice = voice
        self._seed = seed
        self._timeline_s = 0.0
        self._seq = 0
        self._completed: list[int] = []
        self._closed = False
        self._fh: TextIO | None = None
        self._infos = tuple(
            _RunInfo(
                is_audio=run.kind == "audio",
                sanitized=re.sub(r" {2,}", " ", _STRIP_MARKUP.sub("", run.text)).strip(),
                speaker=_display_speaker(run.voice_id),
                style=run.style,
            )
            for run in runs
        )

    def open(self, path: Path) -> None:
        """Open the caption file for writing (for vtt: write the header)."""
        if self._closed:
            raise RuntimeError("writer is already closed")
        self._fh = open(path, "w", encoding="utf-8", newline="\n")  # noqa: SIM115 — closed in finish()
        if self._kind == "vtt":
            notes = ["NOTE pocket-tts-stream subtitles"]
            if self._language is not None:
                notes.append(f"NOTE language: {self._language}")
            if self._voice is not None:
                notes.append(f"NOTE default voice: {self._voice}")
            if self._seed is not None:
                notes.append(f"NOTE seed: {self._seed}")
            self._fh.write("WEBVTT\n\n" + "".join(line + "\n" for line in notes) + "\n")

    def run_done(self, index: int, samples: int) -> None:
        """Advance the timeline for run ``index`` (which just produced ``samples``).

        Chunk mode: a non-empty audio run emits its cue immediately (and
        flushes); a zero-sample run yields a zero-length cue, which is
        legal. Continuous mode writes nothing (``finish`` writes the
        single cue). After ``finish`` this is a no-op.
        """
        if self._closed:
            logger.debug("subtitles already closed; ignoring run_done(%d, %d)", index, samples)
            return
        self._completed.append(index)
        start = self._timeline_s
        self._timeline_s += samples / DEFAULT_SINK_RATE
        if self._mode == "chunk":
            info = self._infos[index]
            if info.is_audio and info.sanitized:
                self._seq += 1
                cue_id = self._seq if self._kind == "srt" else index
                self._write_cue(
                    Cue(
                        id=cue_id,
                        start_s=start,
                        end_s=self._timeline_s,
                        text=info.sanitized,
                        speaker=info.speaker,
                        style=info.style,
                    )
                )

    def finish(self) -> None:
        """Finalize and close the file (idempotent).

        Continuous mode writes the single cue spanning all completed audio
        runs (none if no audio text completed — the vtt file stays
        header-only, the srt file stays empty). Chunk mode writes nothing
        here: every cue was already flushed by ``run_done``.
        """
        if self._closed:
            return
        if self._mode == "continuous" and self._completed:
            infos = [self._infos[index] for index in self._completed]
            texts = [info.sanitized for info in infos if info.is_audio and info.sanitized]
            joined = " ".join(texts)
            if joined:
                speaker = next((info.speaker for info in infos if info.speaker is not None), None)
                self._write_cue(
                    Cue(
                        id=None,
                        start_s=0.0,
                        end_s=self._timeline_s,
                        text=joined,
                        speaker=speaker,
                        style=None,
                    )
                )
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self._closed = True

    def _write_cue(self, cue: Cue) -> None:
        """Write one cue block (id line, timing line, payload, blank line) + flush."""
        fh = self._fh
        if fh is None:
            return
        sep = "." if self._kind == "vtt" else ","
        timing = f"{format_timestamp(cue.start_s, sep)} --> {format_timestamp(cue.end_s, sep)}"
        lines = [str(cue.id), timing, self._payload(cue)] if cue.id is not None else [
            timing,
            self._payload(cue),
        ]
        fh.write("\n".join(lines) + "\n\n")
        fh.flush()

    def _payload(self, cue: Cue) -> str:
        """Cue text: plain for srt; balanced ``<v>``/``<c>`` element pairs for vtt."""
        if self._kind == "srt":
            return cue.text
        text = f"<c {cue.style}>{cue.text}</c>" if cue.style else cue.text
        return f"<v {cue.speaker}>{text}</v>" if cue.speaker else text
