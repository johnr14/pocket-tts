"""Text preprocessing for the streaming TTS pipeline.

Public entry point is ``build_runs`` (run construction); the individual
seams (markers, normalizer, emoji, expand, segmentation, chunking, pause)
are importable submodules and are import-light (no ``torch`` /
``pocket_tts`` at import time).
"""

from .pipeline import build_runs

__all__ = ["build_runs"]
