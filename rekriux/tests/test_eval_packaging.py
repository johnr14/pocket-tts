"""Packaging tests for the eval harness (plan todo 1).

Offline only: the heavy deps are simulated present/absent by planting fakes
or ``None`` in ``sys.modules`` (a ``None`` entry makes the import machinery
raise ``ImportError``), so the real extra never has to be installed and
nothing touches the network or loads a model.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest
import tomllib

from pocket_tts_stream.eval_harness import EVAL_DEPS, ensure_eval_deps
from pocket_tts_stream.eval_harness.runner import _progress_bar


class _HeavyBlocker:
    """Meta-path finder that forbids importing the heavy eval deps."""

    blocked: ClassVar[set[str]] = {"jiwer", "faster_whisper", "ctranslate2", "torch"}

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        if fullname.split(".")[0] in self.blocked:
            raise ImportError(f"blocked in test: {fullname}")


def test_import_eval_harness_pulls_no_heavy_deps(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh import of the package succeeds with every heavy dep forbidden."""
    monkeypatch.setattr(sys, "meta_path", [_HeavyBlocker(), *sys.meta_path])
    monkeypatch.delitem(sys.modules, "pocket_tts_stream.eval_harness", raising=False)
    importlib.import_module("pocket_tts_stream.eval_harness")


def test_ensure_eval_deps_names_missing_jiwer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "jiwer", None)
    with pytest.raises(ImportError) as excinfo:
        ensure_eval_deps()
    assert "jiwer" in str(excinfo.value)
    assert "uv sync --extra eval" in str(excinfo.value)


def test_ensure_eval_deps_names_missing_faster_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "jiwer", types.ModuleType("jiwer"))
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(ImportError, match="faster-whisper"):
        ensure_eval_deps()


def test_ensure_eval_deps_ok_when_both_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "jiwer", types.ModuleType("jiwer"))
    monkeypatch.setitem(sys.modules, "faster_whisper", types.ModuleType("faster_whisper"))
    ensure_eval_deps()


def test_tqdm_in_eval_extra_but_not_in_eval_deps() -> None:
    """tqdm ships with the eval extra but never joins the warn-and-skip probe."""
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    with pyproject.open("rb") as stream:
        data = tomllib.load(stream)
    assert "tqdm" in data["project"]["optional-dependencies"]["eval"]
    assert "tqdm" not in [package for _, package in EVAL_DEPS]


def test_progress_bar_none_when_tqdm_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "tqdm", None)
    assert _progress_bar(5) is None


def test_progress_bar_total_when_tqdm_present() -> None:
    pytest.importorskip("tqdm")
    bar = _progress_bar(3)
    assert bar is not None
    assert bar.total == 3
    bar.close()
