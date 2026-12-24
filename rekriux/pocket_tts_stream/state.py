"""Generation runs and the voice-pack index.

``Run`` is the single source of truth for one generation unit: an audio
segment or a silence pause. Its ``state`` holds a pocket-tts model state —
the dict of tensors returned by ``TTSModel.get_state_for_audio_prompt(audio)``
or ``init_states(model, 1, 1)`` from ``pocket_tts.modules.stateful_module``
(used when no voice prompt is available) — typed as ``Any`` on purpose.
This module does NOT import pocket-tts (or torch) so importing it stays
cheap; the pocket-tts API is referenced in docstrings only.

``VoicePackIndex`` indexes the voice-pack tree: one subdirectory per
``voice_id``, ``speaker_<LANG>`` for the voice's default and ``<style>_<LANG>``
for style voices, where ``<LANG>`` is the last underscore-separated segment of
the stem, lowercased. A same-named ``.safetensors`` sidecar (a precomputed
model state exported via pocket-tts' ``export_model_state``) is preferred
over the audio file when both exist — the precomputed fast path. There is no
file watcher and no background thread (D9): re-scanning is always explicit,
via ``reload()`` (call it on a resolution cache-miss or on ``<|rescan|>``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

_KINDS = frozenset({"audio", "pause"})
_AUDIO_EXTS = frozenset({".wav", ".mp3", ".ogg", ".flac"})
#: Key under which a voice's default (``speaker_<LANG>``) is stored.
SPEAKER = "speaker"


@dataclass
class Run:
    """One generation unit: ``"audio"`` (text to synthesize) or ``"pause"``
    (``ms`` of silence, empty ``text``; ``language``/``state`` conventionally
    ``None``).

    Generation parameters (temp, sampler_decode_steps, noise_clamp, quantize, ...)
    are deliberately NOT fields here (H2) — they belong to the model cache,
    not to a run.
    """

    kind: str
    language: str | None
    state: Any | None
    voice_id: str | None
    style: str | None
    text: str
    ms: int | None

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"Run.kind must be 'audio' or 'pause', got {self.kind!r}")
        if self.kind == "pause":
            if not isinstance(self.ms, int) or isinstance(self.ms, bool) or self.ms < 0:
                raise ValueError(f"Run('pause').ms must be an int >= 0, got {self.ms!r}")
            if self.text:
                raise ValueError(f"Run('pause').text must be empty, got {self.text!r}")
        elif self.ms is not None:
            raise ValueError(f"Run('audio').ms must be None, got {self.ms!r}")


class VoicePackIndex:
    """Explicit index of the voice-pack tree (no watcher, no threads — D9).

    ``root`` holds one subdirectory per ``voice_id``. ``get`` never
    re-scans; call ``reload()`` after the tree changes. A missing ``root``
    yields an empty index rather than raising (the caller decides how to
    report it).
    """

    def __init__(self, root: Path) -> None:
        self.root: Path = root
        self._index: dict[str, dict[str, dict[str, Path]]] = {}

    def scan(self) -> None:
        """Clear and rebuild the index from ``root`` (idempotent)."""
        index: dict[str, dict[str, dict[str, Path]]] = {}
        if self.root.is_dir():
            for voice_dir in sorted(self.root.iterdir()):
                if not voice_dir.is_dir():
                    continue
                voices = self._scan_voice(voice_dir)
                if voices:
                    index[voice_dir.name] = voices
        self._index = index

    def reload(self) -> None:
        """Explicit re-scan (cache-miss or ``<|rescan|>``); no restart needed."""
        self.scan()

    def get(self, voice_id: str, lang: str, style: str | None = None) -> Path | None:
        """Resolve a voice file; ``style=None`` means the voice's default.

        ``lang`` is matched case-insensitively, ``style`` verbatim. Never
        re-scans: any miss yields ``None``.
        """
        langs = self._index.get(voice_id)
        if langs is None:
            return None
        return langs.get(lang.lower(), {}).get(SPEAKER if style is None else style)

    def has_voice(self, voice_id: str) -> bool:
        """Whether ``voice_id`` has at least one indexed voice file."""
        return voice_id in self._index

    @staticmethod
    def _scan_voice(voice_dir: Path) -> dict[str, dict[str, Path]]:
        by_lang: dict[str, dict[str, Path]] = {}
        for entry in sorted(voice_dir.iterdir()):
            if not entry.is_file():
                continue
            ext = entry.suffix.lower()
            is_sidecar = ext == ".safetensors"
            if not is_sidecar and ext not in _AUDIO_EXTS:
                continue
            name, _, lang = entry.stem.rpartition("_")
            if not name or not lang:
                continue
            style = SPEAKER if name.lower() == "speaker" else name
            styles = by_lang.setdefault(lang.lower(), {})
            # A sidecar (precomputed state) wins over any audio file for the
            # same (lang, style); among audio files, the first in sorted
            # order wins.
            if is_sidecar or style not in styles:
                styles[style] = entry
        return by_lang
