"""Transcriber interface + faster-whisper backend tests (plan: wer-validation, todo 4).

Fully offline: the faster-whisper code path is exercised through a fake
``faster_whisper`` module in ``sys.modules`` (todo-1's trick), so no model is
ever constructed and no network is touched. ``FakeTranscriber`` (the shared
conftest stand-in) proves the ``Transcriber`` protocol contract offline.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
from conftest import FakeTranscriber

from pocket_tts_stream.eval_harness.transcribers import (
    TRANSCRIBERS,
    FasterWhisperTranscriber,
    Transcriber,
    Transcript,
    _whisper_language,
    create_transcriber,
)


def _install_fake_faster_whisper(monkeypatch: pytest.MonkeyPatch, segments, info):
    """Swap in a fake faster_whisper module; return (calls, constructed) recorders."""
    calls: dict = {}
    constructed: list = []

    class FakeWhisperModel:
        def __init__(self, model_size, device=None, compute_type=None):
            constructed.append((model_size, device, compute_type))

        def transcribe(self, path, language=None):
            calls["transcribe"] = (path, language)
            return iter(segments), info

    fw = types.ModuleType("faster_whisper")
    fw.__dict__["WhisperModel"] = FakeWhisperModel
    # ensure_eval_deps probes jiwer first — fake it too so the probe is
    # deterministic on a base install (no eval extra).
    monkeypatch.setitem(sys.modules, "jiwer", types.ModuleType("jiwer"))
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    return calls, constructed


def _tracked_segments(texts: list[str], done: list):
    for text in texts:
        yield types.SimpleNamespace(text=text)
    done.append(True)  # reached only if the generator is fully iterated


# --- interface contract ---


def test_fake_transcriber_satisfies_protocol():
    fake = FakeTranscriber("hello world")
    assert isinstance(fake, Transcriber)
    assert fake.transcribe(Path("a.wav"), "en") == Transcript(text="hello world", lang="en")


def test_transcript_has_exactly_text_and_lang_fields():
    assert list(Transcript.__dataclass_fields__) == ["text", "lang"]


# --- registry / factory ---


def test_registry_has_exactly_one_backend():
    assert set(TRANSCRIBERS) == {"faster-whisper"}


def test_factory_returns_faster_whisper_backend():
    assert isinstance(create_transcriber("faster-whisper"), FasterWhisperTranscriber)


def test_factory_kwargs_reach_backend(monkeypatch, tmp_path):
    done: list = []
    info = types.SimpleNamespace(language="en")
    _, constructed = _install_fake_faster_whisper(
        monkeypatch, _tracked_segments([" hi "], done), info
    )
    t = create_transcriber("faster-whisper", model_size="base")
    out = t.transcribe(tmp_path / "a.wav", "en")
    assert out.text == "hi"
    # kwargs pass through to the lazy WhisperModel construction.
    assert constructed == [("base", "cpu", "int8")]


def test_factory_unknown_name_raises_value_error():
    with pytest.raises(ValueError, match="cohere"):
        create_transcriber("cohere")


# --- missing-package path (warn-and-skip seam) ---


def test_missing_faster_whisper_raises_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "jiwer", types.ModuleType("jiwer"))
    # None in sys.modules makes importlib.import_module raise, which
    # ensure_eval_deps converts to an ImportError naming the package.
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(ImportError, match="faster-whisper"):
        FasterWhisperTranscriber().transcribe(Path("a.wav"), "en")


# --- real code path against a fake faster_whisper module ---


def test_transcribe_is_lazy_iterates_fully_and_maps_language(monkeypatch, tmp_path):
    done: list = []
    info = types.SimpleNamespace(language="en")
    calls, constructed = _install_fake_faster_whisper(
        monkeypatch, _tracked_segments([" hello ", "world "], done), info
    )
    audio = tmp_path / "sample.wav"
    t = FasterWhisperTranscriber()
    assert constructed == []  # lazy: nothing built at __init__

    out = t.transcribe(audio, "english_2026-04_24l")

    assert out == Transcript(text="hello world", lang="en")
    assert done == [True]  # generator fully iterated
    assert constructed == [("small", "cpu", "int8")]
    assert calls["transcribe"] == (str(audio), "en")


def test_transcribe_auto_detect_passes_none(monkeypatch, tmp_path):
    done: list = []
    info = types.SimpleNamespace(language="fr")  # as if Whisper detected French
    calls, _ = _install_fake_faster_whisper(monkeypatch, _tracked_segments(["bonjour"], done), info)
    out = FasterWhisperTranscriber().transcribe(tmp_path / "a.wav", None)
    assert calls["transcribe"][1] is None
    assert out.lang == "fr"


def test_model_constructed_once_and_cached(monkeypatch, tmp_path):
    done: list = []
    info = types.SimpleNamespace(language="en")
    _, constructed = _install_fake_faster_whisper(
        monkeypatch, _tracked_segments(["a", "b"], done), info
    )
    t = FasterWhisperTranscriber()
    t.transcribe(tmp_path / "a.wav", "en")
    t.transcribe(tmp_path / "b.wav", "fr")
    assert len(constructed) == 1


# --- language mapping (plan-fixed substring rule) ---


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("en", "en"),
        ("english", "en"),
        ("english_2026-04_24l", "en"),
        ("fr", "fr"),
        ("french", "fr"),  # trap: "french" contains "en" — fr wins
        ("french_24l", "fr"),
        (None, None),
        ("", None),
        ("de", None),
        ("german_24l", None),
        ("es", None),
        ("spanish_24l", None),
        ("it", None),
        ("italian", None),
        ("pt", None),
        ("portuguese", None),
    ],
)
def test_whisper_language_mapping(language, expected):
    assert _whisper_language(language) == expected
