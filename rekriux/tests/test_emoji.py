"""T6 — emoji mode application (strip/describe/keep) with marker protection.

The ``emoji`` package (2.15.0 per uv.lock) supplies canonical names for
``describe``; the module under test must degrade gracefully when the package
cannot be imported (G13): ``describe`` then behaves as ``keep`` with exactly
one module-level warning, while ``strip`` falls back to codepoint-range
detection. The "package absent" case is simulated by blocking ``emoji`` in
``sys.modules`` and reloading the module (restored in the fixture teardown).
"""

from __future__ import annotations

import importlib
import logging
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from unittest import mock

import pytest

# The project is a virtual (unpackaged) one, so `uv run pytest` does not put
# the project root on sys.path (only `python -c` does). Ensure it, idempotently.
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from emoji import EMOJI_DATA

from preprocessing.emoji import apply_emoji


def _canonical_name(char: str) -> str:
    """Expected spoken name straight from the installed package data: the
    ``en`` field with its colon delimiters removed and spaces turned into
    underscores (the module's contract, derived from the raw data here)."""
    name = EMOJI_DATA[char]["en"]
    return name.strip(":").replace(" ", "_")


@pytest.fixture
def emoji_absent() -> Iterator[ModuleType]:
    """Given the ``emoji`` package cannot be imported, yield the module
    reloaded without it; teardown restores the working import."""
    import preprocessing.emoji as mod

    with mock.patch.dict(sys.modules, {"emoji": None}):
        importlib.reload(mod)
        yield mod
    importlib.reload(mod)


def test_strip_removes_emoji_keeps_spacing() -> None:
    # Given text with an emoji after a space, when stripped,
    # then the glyph is gone but the preceding space and text survive
    assert apply_emoji("hi 😊", "strip") == "hi "


def test_strip_removes_attached_variation_selector() -> None:
    # Given an emoji carrying an explicit variation selector, when stripped,
    # then the glyph and its selector are removed together
    assert apply_emoji("hi ☀\ufe0f", "strip") == "hi "


def test_strip_removes_entire_zwj_cluster() -> None:
    # Given a ZWJ-joined cluster, when stripped,
    # then the whole cluster (ZWJs included) is removed as one unit
    assert apply_emoji("👨\u200d👩", "strip") == ""
    assert apply_emoji("a 👨\u200d👩 b", "strip") == "a  b"


def test_describe_replaces_with_package_name() -> None:
    # Given text with an emoji, when described,
    # then the glyph is replaced by the package's canonical name
    assert apply_emoji("hi 😊", "describe") == f"hi {_canonical_name('😊')}"


def test_describe_zwj_cluster_joins_component_names() -> None:
    # Given a non-RGI ZWJ cluster (no single package entry for it),
    # when described, then it is named from its components, underscore-joined
    expected = "_".join(_canonical_name(c) for c in ("👨", "👩"))
    assert apply_emoji("👨\u200d👩", "describe") == expected


def test_describe_rgi_cluster_uses_cluster_entry() -> None:
    # Given an RGI ZWJ cluster that IS a single package entry,
    # when described, then the cluster's own name is used
    family = "👨\u200d👩\u200d👧\u200d👦"
    assert apply_emoji(family, "describe") == _canonical_name(family)


def test_marker_payload_survives_byte_identical() -> None:
    # Given an emoji inside a marker payload and one outside it, when stripped,
    # then the marker is untouched byte-for-byte and only the outer emoji goes
    assert apply_emoji("<|voice:😀|> hi 😊", "strip") == "<|voice:😀|> hi "
    assert apply_emoji("<|voice:😀|> hi 😊", "describe") == (
        "<|voice:😀|> hi " + _canonical_name("😊")
    )
    assert apply_emoji("<|set_emoji:strip|> 👨\u200d👩", "keep") == "<|set_emoji:strip|> 👨\u200d👩"


def test_keep_returns_input_identical() -> None:
    # Given any text with markers and emoji, when kept,
    # then the output is the input itself
    text = "<|voice:😀|> hi 😊 👨\u200d👩 https://x.example"
    assert apply_emoji(text, "keep") == text


def test_unknown_mode_behaves_as_keep_and_warns(caplog) -> None:
    # Given a mode that is none of strip/describe/keep, when applied,
    # then the text comes back unchanged and exactly one warning is logged
    with caplog.at_level(logging.DEBUG):
        assert apply_emoji("hi 😊", "explode") == "hi 😊"
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.WARNING
    assert "explode" in caplog.records[0].getMessage()


def test_describe_degrades_to_keep_when_package_absent(
    emoji_absent, caplog: pytest.LogCaptureFixture
) -> None:
    # Given the emoji package cannot be imported, when describe is requested
    # (twice), then the glyph stays in place and exactly one warning appears
    with caplog.at_level(logging.DEBUG):
        out1 = emoji_absent.apply_emoji("hi 😊", "describe")
        out2 = emoji_absent.apply_emoji("hi 😊", "describe")
    assert out1 == "hi 😊"
    assert out2 == "hi 😊"
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.WARNING
    assert "emoji" in caplog.records[0].getMessage()


def test_strip_still_works_when_package_absent(
    emoji_absent, caplog: pytest.LogCaptureFixture
) -> None:
    # Given the emoji package cannot be imported, when strip is requested,
    # then the glyph is removed via the codepoint-range fallback, silently
    with caplog.at_level(logging.DEBUG):
        out = emoji_absent.apply_emoji("hi 😊", "strip")
    assert out == "hi "
    assert caplog.records == []


def test_exotic_tokens_pass_through_and_log_once(caplog) -> None:
    # Given a URL, an @mention, a #hashtag and CJK, each repeated,
    # when kept, then every token passes through untouched and each
    # DISTINCT token is logged exactly once (deduped, no spam)
    text = "see https://x.example/a and @alice #topic 你好 🎉"
    with caplog.at_level(logging.DEBUG):
        out = apply_emoji(text, "keep")
    assert out == text
    exotic = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(exotic) == 4
