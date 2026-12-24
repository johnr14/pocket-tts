"""Pluggable transcriber interface + faster-whisper backend (plan: wer-validation, todo 4).

``Transcriber`` is the ASR seam between the eval runner (todo 6) and a
speech-recognition backend: Path-only input, :class:`Transcript` output.
``FasterWhisperTranscriber`` is the only implemented backend (CPU-first repo:
no key, no GPU, no repo-side resample helper — faster-whisper decodes and
resamples any audio file internally from a path). The interface is shaped so
the documented future Nvidia adapters (RNNT/TDT) fit without rework; no code
for them here.

faster_whisper is imported lazily inside methods (never at module top), so a
base install imports this module cleanly and a missing package surfaces as
the warn-and-skip ``ImportError`` from :func:`ensure_eval_deps`. The
``WhisperModel`` itself is constructed on the first ``transcribe`` call (not
``__init__``) and cached on the instance for subsequent calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pocket_tts_stream.eval_harness import ensure_eval_deps


@dataclass
class Transcript:
    """One ASR result (stable field contract for the runner, todo 6)."""

    text: str
    lang: str | None


@runtime_checkable
class Transcriber(Protocol):
    """ASR backend seam: a Path in, a :class:`Transcript` out.

    Path-only by design (faster-whisper handles decode + resample
    internally); widen the input type only when a real array-hungry adapter
    lands.
    """

    def transcribe(self, audio: Path, language: str | None) -> Transcript: ...


def _whisper_language(language: str | None) -> str | None:
    """Map a pocket-tts language name to a Whisper code (``en``/``fr``).

    Plan-fixed substring rule (the repo's only short-code helper is the
    private ``_LANGUAGE_TO_CODE`` dict in ``preprocessing/expand.py``, with no
    public wrapper — not cleanly reusable across packages): a name containing
    ``french``/``fr`` -> ``fr``, one containing ``english``/``en`` -> ``en``,
    anything else (de/es/it/pt, unknown, empty, None) -> ``None`` =
    faster-whisper auto-detect. ``fr`` MUST be checked first: "french"
    itself contains "en".
    """
    if not language:
        return None
    lang = language.strip().lower()
    if "french" in lang or "fr" in lang:
        return "fr"
    if "english" in lang or "en" in lang:
        return "en"
    return None


class FasterWhisperTranscriber:
    """faster-whisper backend (CPU int8) — the only implemented backend.

    Lazy by construction: no import and no model load happen in ``__init__``;
    the first :meth:`transcribe` call probes the eval deps, imports
    faster_whisper, builds ``WhisperModel(model_size, device="cpu",
    compute_type="int8")`` and caches it on the instance.
    """

    def __init__(self, model_size: str = "small") -> None:
        self._model_size = model_size
        self._model: Any | None = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            ensure_eval_deps()
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self._model_size, device="cpu", compute_type="int8")
        return self._model

    def transcribe(self, audio: Path, language: str | None) -> Transcript:
        """Transcribe an audio file; ``language=None`` lets Whisper auto-detect."""
        model = self._ensure_model()
        segments, info = model.transcribe(str(audio), language=_whisper_language(language))
        # The generator must be fully consumed: faster-whisper runs the
        # transcription lazily as segments are pulled. Segment texts already
        # carry their leading spaces, so join with "" and strip the edges.
        text = "".join(segment.text for segment in segments).strip()
        return Transcript(text=text, lang=info.language)


#: Backend registry — exactly one entry (faster-whisper is the only backend).
TRANSCRIBERS: dict[str, type[Transcriber]] = {"faster-whisper": FasterWhisperTranscriber}


def create_transcriber(name: str, **kwargs: Any) -> Transcriber:
    """Build a transcriber by registry name; ``ValueError`` on unknown names."""
    try:
        cls = TRANSCRIBERS[name]
    except KeyError:
        raise ValueError(
            f"unknown transcriber {name!r}; available: {', '.join(sorted(TRANSCRIBERS))}"
        ) from None
    return cls(**kwargs)
