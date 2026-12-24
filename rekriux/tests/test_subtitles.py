"""Golden tests for pocket_tts_stream.subtitles (subtitles-followups T6).

Every scenario drives a ``SubtitleWriter`` over ``tmp_path`` and diffs the
written file's bytes against hand-computed expected strings.

Fixed main scenario: runs = [audio "hello world" (voice "alba", 24000
samples), pause 250 ms (6000 samples), audio "bye" (style "whisper",
48000 samples)], driven by ``run_done(0, 24000)`` / ``run_done(1, 6000)`` /
``run_done(2, 48000)`` / ``finish()``; writers are built with
``language="en", voice="alba", seed=42`` (the full four-line NOTE header).
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pocket_tts_stream.state import Run
from pocket_tts_stream.subtitles import Cue, SubtitleWriter, format_timestamp

# --- Expected bytes (hand-computed from the fixed scenario) --------------------

NOTE_ALL = (
    "NOTE pocket-tts-stream subtitles\n"
    "NOTE language: en\n"
    "NOTE default voice: alba\n"
    "NOTE seed: 42\n"
)

VTT_HEADER = f"WEBVTT\n\n{NOTE_ALL}\n"

SRT_CHUNK = (
    "1\n"
    "00:00:00,000 --> 00:00:01,000\n"
    "hello world\n"
    "\n"
    "2\n"
    "00:00:01,250 --> 00:00:03,250\n"
    "bye\n"
    "\n"
)

VTT_CHUNK = VTT_HEADER + (
    "0\n"
    "00:00:00.000 --> 00:00:01.000\n"
    "<v alba>hello world</v>\n"
    "\n"
    "2\n"
    "00:00:01.250 --> 00:00:03.250\n"
    "<c whisper>bye</c>\n"
    "\n"
)

VTT_CONTINUOUS = VTT_HEADER + (
    "00:00:00.000 --> 00:00:03.250\n"
    "<v alba>hello world bye</v>\n"
    "\n"
)

SRT_CONTINUOUS = "00:00:00,000 --> 00:00:03,250\nhello world bye\n\n"


# --- Scenario helpers ----------------------------------------------------------


def _run(
    kind: str,
    text: str,
    *,
    voice_id: str | None = None,
    style: str | None = None,
    ms: int | None = None,
) -> Run:
    """One test run: audio (language "en") or pause (language None)."""
    return Run(
        kind=kind,
        language="en" if kind == "audio" else None,
        state=None,
        voice_id=voice_id,
        style=style,
        text=text,
        ms=ms,
    )


def main_runs() -> list[Run]:
    return [
        _run("audio", "hello world", voice_id="alba"),
        _run("pause", "", ms=250),
        _run("audio", "bye", style="whisper"),
    ]


def writer(kind: str, mode: str, runs: list[Run]) -> SubtitleWriter:
    return SubtitleWriter(kind=kind, mode=mode, runs=runs, language="en", voice="alba", seed=42)


def drive_all(w: SubtitleWriter, path: Path) -> None:
    """Full main scenario: all three runs complete, then finish."""
    w.open(path)
    w.run_done(0, 24000)
    w.run_done(1, 6000)
    w.run_done(2, 48000)
    w.finish()


def drive_interrupt(w: SubtitleWriter, path: Path) -> None:
    """Interrupt: only run 0 completes (12000 samples = 0.5 s), then finish."""
    w.open(path)
    w.run_done(0, 12000)
    w.finish()


# --- Golden: srt/chunk (plan acceptance criteria) ------------------------------


def test_srt_chunk_golden(tmp_path: Path) -> None:
    path = tmp_path / "main.srt"
    drive_all(writer("srt", "chunk", main_runs()), path)
    assert path.read_bytes() == SRT_CHUNK.encode("utf-8")


def test_vtt_chunk_golden(tmp_path: Path) -> None:
    path = tmp_path / "main.vtt"
    drive_all(writer("vtt", "chunk", main_runs()), path)
    assert path.read_bytes() == VTT_CHUNK.encode("utf-8")


# --- Golden: continuous mode ----------------------------------------------------


def test_vtt_continuous_golden(tmp_path: Path) -> None:
    path = tmp_path / "main.vtt"
    drive_all(writer("vtt", "continuous", main_runs()), path)
    assert path.read_bytes() == VTT_CONTINUOUS.encode("utf-8")


def test_srt_continuous_golden(tmp_path: Path) -> None:
    path = tmp_path / "main.srt"
    drive_all(writer("srt", "continuous", main_runs()), path)
    assert path.read_bytes() == SRT_CONTINUOUS.encode("utf-8")


def test_continuous_pause_only_vtt_is_header_only(tmp_path: Path) -> None:
    path = tmp_path / "pause.vtt"
    w = writer("vtt", "continuous", [_run("pause", "", ms=250)])
    w.open(path)
    w.run_done(0, 6000)
    w.finish()
    assert path.read_bytes() == VTT_HEADER.encode("utf-8")


def test_continuous_pause_only_srt_is_empty(tmp_path: Path) -> None:
    path = tmp_path / "pause.srt"
    w = writer("srt", "continuous", [_run("pause", "", ms=250)])
    w.open(path)
    w.run_done(0, 6000)
    w.finish()
    assert path.read_bytes() == b""


# --- Sanitization -----------------------------------------------------------------


def test_sanitize_strips_markup_and_collapses_spaces(tmp_path: Path) -> None:
    path = tmp_path / "san.srt"
    w = writer("srt", "chunk", [_run("audio", "A <|junk|> B")])
    w.open(path)
    w.run_done(0, 24000)
    w.finish()
    assert path.read_bytes() == b"1\n00:00:00,000 --> 00:00:01,000\nA B\n\n"


# --- format_timestamp ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "sep", "expected"),
    [
        (0, ",", "00:00:00,000"),
        (240.5, ".", "00:04:00.500"),
        (86400, ",", "24:00:00,000"),
        (-5, ".", "00:00:00.000"),
    ],
)
def test_format_timestamp(seconds: float, sep: str, expected: str) -> None:
    assert format_timestamp(seconds, sep) == expected


# --- Zero-sample runs / invalid constructor arguments ------------------------------


def test_zero_sample_audio_run_emits_zero_length_cue(tmp_path: Path) -> None:
    path = tmp_path / "zero.srt"
    w = writer("srt", "chunk", [_run("audio", "hi", voice_id="alba")])
    w.open(path)
    w.run_done(0, 0)
    w.finish()
    assert path.read_bytes() == b"1\n00:00:00,000 --> 00:00:00,000\nhi\n\n"


@pytest.mark.parametrize(("kind", "mode"), [("txt", "chunk"), ("srt", "both")])
def test_invalid_kind_or_mode_rejected(kind: str, mode: str) -> None:
    with pytest.raises(ValueError):
        SubtitleWriter(kind=kind, mode=mode, runs=main_runs(), language="en", voice="alba", seed=42)


# --- Interrupt simulation (cancel_resume): a cancelled run leaves a valid file -----


def test_interrupt_continuous_finalizes_one_cue_at_elapsed_time(tmp_path: Path) -> None:
    path = tmp_path / "interrupt.vtt"
    drive_interrupt(writer("vtt", "continuous", main_runs()), path)
    expected = VTT_HEADER + "00:00:00.000 --> 00:00:00.500\n<v alba>hello world</v>\n\n"
    assert path.read_bytes() == expected.encode("utf-8")


def test_interrupt_chunk_srt_leaves_valid_single_cue(tmp_path: Path) -> None:
    path = tmp_path / "interrupt.srt"
    drive_interrupt(writer("srt", "chunk", main_runs()), path)
    assert path.read_bytes() == b"1\n00:00:00,000 --> 00:00:00,500\nhello world\n\n"


def test_interrupt_chunk_vtt_leaves_valid_single_cue(tmp_path: Path) -> None:
    path = tmp_path / "interrupt.vtt"
    drive_interrupt(writer("vtt", "chunk", main_runs()), path)
    expected = VTT_HEADER + "0\n00:00:00.000 --> 00:00:00.500\n<v alba>hello world</v>\n\n"
    assert path.read_bytes() == expected.encode("utf-8")


# --- Stale state: finish() is idempotent; run_done() after close is a no-op --------


def test_finish_twice_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "twice.srt"
    w = writer("srt", "chunk", main_runs())
    drive_all(w, path)
    first = path.read_bytes()
    w.finish()
    assert path.read_bytes() == first


def test_run_done_after_finish_is_noop(tmp_path: Path) -> None:
    path = tmp_path / "noop.srt"
    w = writer("srt", "chunk", main_runs())
    w.open(path)
    w.run_done(0, 24000)
    w.finish()
    before = path.read_bytes()
    w.run_done(1, 6000)
    w.run_done(2, 48000)
    assert path.read_bytes() == before


# --- Adversarial: malformed markup --------------------------------------------------
# The sanitizer strips every complete `<...>` fragment; a dangling `<` with no
# closing `>` cannot form a VTT tag and stays literal (inert in cue text).


@pytest.mark.parametrize(
    ("text", "expected_payload"),
    [
        ("hey <v evil", "hey <v evil"),
        ("<c a><b>mixed</c>", "mixed"),
        ("<<<<<", "<<<<<"),
        ("<>", None),
        ("   ", None),
    ],
)
def test_malformed_markup_probes(tmp_path: Path, text: str, expected_payload: str | None) -> None:
    path = tmp_path / "adv.srt"
    w = writer("srt", "chunk", [_run("audio", text)])
    w.open(path)
    w.run_done(0, 24000)
    w.finish()
    if expected_payload is None:
        assert path.read_bytes() == b""
    else:
        assert path.read_bytes() == f"1\n00:00:00,000 --> 00:00:01,000\n{expected_payload}\n\n".encode()


# --- Adversarial: prompt injection ---------------------------------------------------
# User text lands in a caption file a player/browser may parse as VTT markup;
# after sanitization the srt output carries no `<` at all, and the vtt output
# carries only the writer's own balanced element wrappers.


@pytest.mark.parametrize(
    "text",
    ["hi <v x> there", "bye </v> now", "NOTE evil", "WEBVTT"],
)
def test_injection_probes_leave_no_angle_in_srt(tmp_path: Path, text: str) -> None:
    path = tmp_path / "inj.srt"
    w = writer("srt", "chunk", [_run("audio", text)])
    w.open(path)
    w.run_done(0, 24000)
    w.finish()
    assert "<" not in path.read_text(encoding="utf-8")


def test_injection_probes_vtt_carries_only_writer_wrappers(tmp_path: Path) -> None:
    path = tmp_path / "inj.vtt"
    w = writer("vtt", "chunk", [_run("audio", "hi <v x> there", voice_id="alba", style="whisper")])
    w.open(path)
    w.run_done(0, 24000)
    w.finish()
    expected = VTT_HEADER + "0\n00:00:00.000 --> 00:00:01.000\n<v alba><c whisper>hi there</c></v>\n\n"
    assert path.read_bytes() == expected.encode("utf-8")


# --- API shape -----------------------------------------------------------------------


def test_cue_is_frozen_value_object() -> None:
    """Cue is immutable: the frozen dataclass rejects any field reassignment."""
    cue = Cue(id=1, start_s=0.0, end_s=1.0, text="hi", speaker="alba", style=None)
    field = "text"  # via a variable so static checkers see a dispatch, not a literal assignment
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(cue, field, "other")
