"""WER/CER eval harness for pocket-tts-stream (optional ``eval`` extra).

Importing this package is always safe: the module top pulls stdlib only, so
a base install (no ``jiwer`` / ``faster-whisper``) imports it cleanly. The
heavy dependencies are imported lazily inside functions; call
:func:`ensure_eval_deps` first — it raises a single ``ImportError`` naming
the missing package, which callers convert to a warning + skip (the repo's
warn-and-skip convention, exit 0).
"""

from __future__ import annotations

import importlib

# (import name, distribution name) pairs, probed in order.
EVAL_DEPS: tuple[tuple[str, str], ...] = (
    ("jiwer", "jiwer"),
    ("faster_whisper", "faster-whisper"),
    ("yaml", "pyyaml"),
)


def ensure_eval_deps() -> None:
    """Probe the eval dependencies with real imports.

    Raises:
        ImportError: naming the first missing package (missing or a broken
            install), so the caller can warn-and-skip with a message that
            names it.
    """
    for module_name, package in EVAL_DEPS:
        try:
            importlib.import_module(module_name)
        except ImportError as exc:
            raise ImportError(
                f"the optional package {package!r} could not be imported "
                f"(missing or a broken install; install the eval extra: "
                f"uv sync --extra eval)"
            ) from exc
