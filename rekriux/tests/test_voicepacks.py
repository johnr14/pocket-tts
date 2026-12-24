"""T4 — VoicePackIndex scanning/resolution and Run validation.

The voice tree is a fake under pytest ``tmp_path`` (never the repo's real
``voices/``); the files are zero-byte because the index only reads names.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

# The project is a virtual (unpackaged) one, so `uv run pytest` does not put
# the project root on sys.path (only `python -c` does). Ensure it, idempotently.
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from pocket_tts_stream.state import Run, VoicePackIndex


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _scanned_bob(tmp_path: Path) -> VoicePackIndex:
    """Given a voice pack with a default EN voice and an FR whisper style,
    when the index is scanned, then it is ready for resolution tests."""
    _touch(tmp_path / "bob" / "speaker_en.wav")
    _touch(tmp_path / "bob" / "whisper_fr.wav")
    index = VoicePackIndex(tmp_path)
    index.scan()
    return index


def test_scan_indexes_default_and_style(tmp_path: Path) -> None:
    # Given a voice pack with one default and one style voice, when scanned,
    # then both are indexed: voice -> lang (lowercased) -> {"speaker" | style} -> path
    index = _scanned_bob(tmp_path)
    assert index._index == {
        "bob": {
            "en": {"speaker": tmp_path / "bob" / "speaker_en.wav"},
            "fr": {"whisper": tmp_path / "bob" / "whisper_fr.wav"},
        }
    }


def test_get_resolves_default_style_and_misses(tmp_path: Path) -> None:
    # Given a scanned index, when resolving existing pairs and misses,
    # then hits yield the exact path and misses yield None
    index = _scanned_bob(tmp_path)
    assert index.get("bob", "en") == tmp_path / "bob" / "speaker_en.wav"
    assert index.get("bob", "fr", "whisper") == tmp_path / "bob" / "whisper_fr.wav"
    assert index.get("bob", "de") is None
    assert index.get("alice", "en") is None
    assert index.get("bob", "en", "whisper") is None


def test_reload_picks_up_new_voice(tmp_path: Path) -> None:
    # Given a scanned index without an es voice, when a default es voice
    # appears and the index is explicitly reloaded, then it resolves without
    # a process restart
    index = _scanned_bob(tmp_path)
    assert index.get("bob", "es") is None
    _touch(tmp_path / "bob" / "speaker_es.wav")
    index.reload()
    assert index.get("bob", "es") == tmp_path / "bob" / "speaker_es.wav"


def test_sidecar_wins_over_audio(tmp_path: Path) -> None:
    # Given both an audio file and a precomputed .safetensors sidecar for the
    # same (lang, style), when resolving, then the sidecar (fast path) wins
    _touch(tmp_path / "bob" / "speaker_fr.wav")
    _touch(tmp_path / "bob" / "speaker_fr.safetensors")
    index = VoicePackIndex(tmp_path)
    index.scan()
    assert index.get("bob", "fr") == tmp_path / "bob" / "speaker_fr.safetensors"


def test_has_voice(tmp_path: Path) -> None:
    # Given a scanned index, when asking about a known and an unknown voice,
    # then the known one is reported present and the other absent
    index = _scanned_bob(tmp_path)
    assert index.has_voice("bob") is True
    assert index.has_voice("alice") is False


def test_run_pause_valid() -> None:
    # Given a pause unit: no language/state, empty text, explicit ms,
    # then all fields are preserved in declaration order
    run = Run("pause", None, None, None, None, "", 250)
    assert (run.kind, run.language, run.state, run.voice_id, run.style, run.text, run.ms) == (
        "pause",
        None,
        None,
        None,
        None,
        "",
        250,
    )


def test_run_audio_valid() -> None:
    # Given an audio unit with an opaque state, a voice, text and no ms,
    # then all fields are preserved in declaration order
    state: Any = object()
    run = Run("audio", "en", state, "bob", None, "hi", None)
    assert (run.kind, run.language, run.state, run.voice_id, run.style, run.text, run.ms) == (
        "audio",
        "en",
        state,
        "bob",
        None,
        "hi",
        None,
    )


def test_run_rejects_unknown_kind() -> None:
    # When the kind is neither audio nor pause, then construction raises
    with pytest.raises(ValueError, match="kind"):
        Run("bogus", "en", None, "bob", None, "hi", None)


def test_run_pause_requires_ms() -> None:
    # When a pause has no ms, then construction raises
    with pytest.raises(ValueError, match="ms"):
        Run("pause", None, None, None, None, "", None)


def test_run_pause_rejects_negative_ms() -> None:
    # When a pause has a negative ms, then construction raises
    with pytest.raises(ValueError, match="ms"):
        Run("pause", None, None, None, None, "", -1)


def test_run_pause_rejects_text() -> None:
    # When a pause carries non-empty text, then construction raises
    with pytest.raises(ValueError, match="text"):
        Run("pause", None, None, None, None, "hi", 250)


def test_run_audio_rejects_ms() -> None:
    # When an audio unit carries an ms, then construction raises
    with pytest.raises(ValueError, match="ms"):
        Run("audio", "en", object(), "bob", None, "hi", 5)
