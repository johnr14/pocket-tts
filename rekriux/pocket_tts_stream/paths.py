"""Filesystem paths and sink rate shared across pocket-tts-stream.

Importing this module has no side effects: no directories are created and no
logging is emitted. ``VOICES_ROOT`` resolves ``POCKET_TTS_VOICES_DIR`` exactly
once at import time (an empty value is treated as unset) so tests can
monkeypatch the module attribute instead of the environment.
"""

from __future__ import annotations

import os
from pathlib import Path

_env = os.environ.get("POCKET_TTS_VOICES_DIR")

#: Root directory holding voice packs; ``POCKET_TTS_VOICES_DIR`` or ``./voices``.
VOICES_ROOT: Path = Path(_env) if _env else Path("./voices")

#: Directory holding model weights (constant; no env override by design).
MODELS_DIR: Path = Path("./models")

#: Sample rate (Hz) of audio written to the sink.
DEFAULT_SINK_RATE: int = 24000
