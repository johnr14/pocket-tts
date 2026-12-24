"""Shared pytest fixtures and the suite-wide mock set for pocket-tts-stream.

The project root is added to ``sys.path`` once here, before any test module
imports. This supersedes the per-module bootstrap in the individual test
files (their ``if not in sys.path`` guards make those no-ops once this runs).

## MOCKS
The two lazily-imported pocket-tts entry points the marker resolver calls
(``init_states`` and ``export_model_state``) are patched with recording fakes
so no model is ever downloaded or loaded and no sidecar file is written.
``FakeModel`` stands in for a loaded TTS model; ``shared_model_cache`` and
``shared_voicepack_index`` hand a test a real ``ModelCache`` (backed by the
fake loader) and a scanned voice-pack index over a standard test voice tree.
``FakeTranscriber`` is the canned offline ASR stand-in for the eval-harness
tests (todo 8 of the wer-validation plan). None of this touches the network.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

# Make the project root importable for the whole suite (runs once, before any
# test module; supersedes the per-module ``sys.path`` bootstrap).
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from pocket_tts_stream.eval_harness.transcribers import Transcript
from pocket_tts_stream.model_cache import ModelCache
from pocket_tts_stream.state import VoicePackIndex


class FakeModel:
    """Stand-in for a loaded TTS model; records every prompt-state request."""

    def __init__(self, language: str) -> None:
        self.language = language
        self.flow_lm = object()
        self.prompt_sources: list[Any] = []

    def get_state_for_audio_prompt(
        self, audio_conditioning: Any, truncate: bool = False
    ) -> tuple[str, ...]:
        key = str(audio_conditioning)
        if "failvoice" in key:
            raise ValueError(f"simulated decode failure for {key}")
        self.prompt_sources.append(audio_conditioning)
        return ("prompt", self.language, key)


class FakeTranscriber:
    """Offline ASR stand-in for the eval harness: canned text, never imports faster-whisper.

    ``texts`` is one canned text for every audio (a plain ``str``), a mapping
    ``{audio stem or file name: text}``, or an iterable of ``(name, text)``
    pairs. Every ``transcribe`` call is recorded in ``self.calls`` as
    ``(audio_path, language)``.
    """

    def __init__(
        self, texts: str | dict[str, str] | list[tuple[str, str]], lang: str | None = "en"
    ) -> None:
        self._default = texts if isinstance(texts, str) else None
        self._text: dict[str, str] = {} if isinstance(texts, str) else dict(texts)
        self._lang = lang
        self.calls: list[tuple[Path, str | None]] = []

    def transcribe(self, audio: Path, language: str | None) -> Transcript:
        audio = Path(audio)
        self.calls.append((audio, language))
        if self._default is not None:
            return Transcript(text=self._default, lang=self._lang)
        key = audio.stem if audio.stem in self._text else audio.name
        return Transcript(text=self._text[key], lang=self._lang)


def _make_loader(
    failing: dict[str, Exception] | None = None,
) -> tuple[Any, dict[str, FakeModel], list[str]]:
    """A ``ModelCache`` loader returning one ``FakeModel`` per resolved language."""
    models: dict[str, FakeModel] = {}
    loads: list[str] = []

    def loader(**kwargs: object) -> FakeModel:
        language = str(kwargs["language"])
        loads.append(language)
        if failing and language in failing:
            raise failing[language]
        if language not in models:
            models[language] = FakeModel(language)
        return models[language]

    return loader, models, loads


@pytest.fixture
def patches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch ``init_states`` (fresh builtin sentinel) and ``export_model_state``
    (writes a placeholder) so no real model load or sidecar happens."""
    import pocket_tts
    from pocket_tts.modules import stateful_module

    def fake_init_states(model: Any, batch_size: int, sequence_length: int) -> tuple[str, ...]:
        # ``tuple(...)`` — not a literal: CPython constant-folds a tuple literal
        # into co_consts, which would make every call return the same object.
        return tuple(["builtin"])  # noqa: C409 (see above)

    def fake_export_model_state(state: Any, dest: Any) -> None:
        Path(dest).write_bytes(b"precomputed")

    monkeypatch.setattr(stateful_module, "init_states", fake_init_states)
    monkeypatch.setattr(pocket_tts, "export_model_state", fake_export_model_state)


@pytest.fixture
def shared_model_cache() -> ModelCache:
    """A fresh ``ModelCache`` backed by the fake loader (no real model load)."""
    loader, _models, _loads = _make_loader()
    return ModelCache(loader=loader, now=lambda: 0.0)


@pytest.fixture
def shared_voicepack_index(tmp_path: Path) -> VoicePackIndex:
    """A scanned voice-pack index over a standard test voice tree."""
    root = tmp_path / "voices"
    for voice_id, rels in {
        "alba": {"speaker_en.wav": b"", "speaker_fr.wav": b""},
        "bruno": {"speaker_fr.wav": b"", "excited_fr.wav": b""},
    }.items():
        for rel in rels:
            path = root / voice_id / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
    index = VoicePackIndex(root)
    index.scan()
    return index
