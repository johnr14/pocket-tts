"""Standalone entry point for the v2 streaming CLI.

Thin wrapper so ``python generate_stream_v2.py ...`` works from a source checkout
without an editable install: it puts the project root on ``sys.path`` and hands
off to the Typer app. Prefer the installed ``pocket-tts-stream`` console script
once ``uv sync`` has built the project.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pocket_tts_stream.cli import app

if __name__ == "__main__":
    app()
