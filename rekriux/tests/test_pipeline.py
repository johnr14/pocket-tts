"""T10 — ``build_runs``: marker / normalize / emoji / expand / pause / chunk.

Offline by construction: ``ModelCache`` gets a fake loader, the two
pocket-tts entry points the resolver calls lazily (``init_states`` and
``export_model_state``) are patched with recording fakes, and voice packs
are zero-byte files in ``tmp_path``. The fake ``get_state_for_audio_prompt``
returns a distinct sentinel tuple per source and raises for the designated
"failvoice" source; the patched ``init_states`` returns the shared
``BUILTIN`` sentinel (a fresh object per call, like real states).
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

# The repo is a virtual (unpacked) uv project, so the project root is not on
# sys.path when `uv run pytest` runs. Add it before importing the packages
# under test (T12's install / T17's conftest will supersede this).
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from pocket_tts_stream import paths
from pocket_tts_stream.model_cache import ModelCache
from pocket_tts_stream.state import VoicePackIndex
from preprocessing import markers, pause, pipeline
from preprocessing.pause import DEFAULT_PAUSE_MS, parse_pause_ms
from preprocessing.pipeline import build_runs

#: The patched built-in state sentinel (fresh object per ``init_states`` call).
BUILTIN = ("builtin",)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeModel:
    """Stand-in for a loaded TTS model; records every prompt-state request.

    ``get_state_for_audio_prompt`` returns a distinct sentinel tuple per
    source and raises for any source whose path contains "failvoice".
    """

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


class Patches:
    """Call records for the two patched pocket-tts entry points."""

    def __init__(self) -> None:
        self.init_calls: list[Any] = []
        self.exports: list[Path] = []


@pytest.fixture(autouse=True)
def patches(monkeypatch: pytest.MonkeyPatch) -> Patches:
    """Patch ``init_states`` (returns ``BUILTIN``) and ``export_model_state``
    (writes a placeholder file) so no real model load or sidecar happens."""
    import pocket_tts
    from pocket_tts.modules import stateful_module

    p = Patches()

    def fake_init_states(model: Any, batch_size: int, sequence_length: int) -> tuple[str, ...]:
        p.init_calls.append((model, batch_size, sequence_length))
        # tuple(...) — NOT a tuple literal: CPython constant-folds the
        # literal `("builtin",)` into co_consts, which would make every call
        # return the *same* object (the real init_states returns a fresh
        # state per call, and R18's flush is keyed on that identity).
        return tuple(["builtin"])  # noqa: C409 (see above)

    def fake_export_model_state(state: Any, dest: Any) -> None:
        path = Path(dest)
        p.exports.append(path)
        path.write_bytes(b"precomputed")

    monkeypatch.setattr(stateful_module, "init_states", fake_init_states)
    monkeypatch.setattr(pocket_tts, "export_model_state", fake_export_model_state)
    return p


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _make_loader(
    failing: dict[str, Exception] | None = None,
) -> tuple[Any, dict[str, FakeModel], list[str]]:
    """A ``ModelCache`` loader returning one ``FakeModel`` per language."""
    models: dict[str, FakeModel] = {}
    loads: list[str] = []

    def loader(**kwargs: object) -> FakeModel:
        language = str(kwargs["language"])
        loads.append(language)
        if failing and language in failing:
            raise failing[language]
        return models.setdefault(language, FakeModel(language))

    return loader, models, loads


def _make_cache(loader: Any) -> ModelCache:
    return ModelCache(loader=loader, now=lambda: 0.0)


def _make_models() -> tuple[ModelCache, dict[str, FakeModel], list[str]]:
    """A real ``ModelCache`` backed by the fake loader (plus its records)."""
    loader, models, loads = _make_loader()
    return _make_cache(loader), models, loads


def _make_index(tmp_path: Path, files: dict[str, dict[str, bytes]]) -> VoicePackIndex:
    """Build a voice tree ``{voice_id: {relative file: bytes}}`` and scan it."""
    root = tmp_path / "voices"
    for voice_id, rels in files.items():
        voice_dir = root / voice_id
        voice_dir.mkdir(parents=True)
        for rel, content in rels.items():
            (voice_dir / rel).write_bytes(content)
    index = VoicePackIndex(root)
    index.scan()
    return index


def _build(
    text: str,
    cache: ModelCache,
    index: VoicePackIndex | None,
    *,
    default_voice: str | None = None,
    default_style: str | None = None,
    default_language: str = "en",
    voices_dir: Path | str | None = None,
    expand_contractions: bool = False,
    emoji_mode: str = "describe",
    normalize_on: bool = True,
    numbers_spell: bool = False,
    ellipsis_pause: bool = True,
) -> list:
    """Call ``build_runs`` with the exact spec parameter order."""
    return build_runs(
        text,
        default_voice,
        default_style,
        default_language,
        voices_dir,
        expand_contractions,
        cache,
        index,
        emoji_mode=emoji_mode,
        normalize_on=normalize_on,
        numbers_spell=numbers_spell,
        ellipsis_pause=ellipsis_pause,
    )


def _spy(index: VoicePackIndex) -> dict[str, int]:
    """Wrap a provided index's ``scan``/``reload`` with call counters.

    ``reload`` internally calls ``self.scan``; the guard keeps that inner
    re-scan out of the direct-scan count, so ``{"scan": 0, "reload": 1}``
    proves a provided index is only ever touched through ``<|rescan|>`` (D9).
    """
    calls = {"scan": 0, "reload": 0}
    inside = {"reload": False}
    original_scan, original_reload = index.scan, index.reload

    def scan() -> None:
        if not inside["reload"]:
            calls["scan"] += 1
        original_scan()

    def reload() -> None:
        calls["reload"] += 1
        inside["reload"] = True
        try:
            original_reload()
        finally:
            inside["reload"] = False

    index.scan = scan
    index.reload = reload
    return calls


def _emoji_name(glyph: str) -> str:
    """The installed ``emoji`` package's canonical name for ``glyph`` — the
    independent source of truth for what ``describe`` must produce."""
    import emoji as _emoji

    names = {
        entry["en"].strip(":").replace(" ", "_")
        for key, entry in _emoji.EMOJI_DATA.items()
        if key.startswith(glyph) and "en" in entry
    }
    assert len(names) == 1, f"expected one canonical name for {glyph!r}, got {names}"
    return next(iter(names))


# ---------------------------------------------------------------------------
# G10 — pause value parsing (pause.py)
# ---------------------------------------------------------------------------


def test_pause_ms_numeric() -> None:
    assert parse_pause_ms("500") == 500
    assert parse_pause_ms("  700  ") == 700
    assert parse_pause_ms("0") == 0


def test_pause_ms_bare_and_empty_default() -> None:
    assert DEFAULT_PAUSE_MS == 250
    assert parse_pause_ms(None) == DEFAULT_PAUSE_MS
    assert parse_pause_ms("") == DEFAULT_PAUSE_MS
    assert parse_pause_ms("   ") == DEFAULT_PAUSE_MS


def test_pause_ms_negative_clamps_to_zero_silently(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(pause, "_warned_bad_pause", set())
    with caplog.at_level(logging.WARNING):
        assert parse_pause_ms("-5") == 0
        assert parse_pause_ms("-1000") == 0
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_pause_ms_non_numeric_defaults_and_warns_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(pause, "_warned_bad_pause", set())
    with caplog.at_level(logging.WARNING):
        assert parse_pause_ms("3.5") == DEFAULT_PAUSE_MS
        assert parse_pause_ms("3.5") == DEFAULT_PAUSE_MS
        assert parse_pause_ms("abc") == DEFAULT_PAUSE_MS
    bad = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(bad) == 2  # one per distinct bad value, not per occurrence
    assert any("'3.5'" in m for m in bad)
    assert any("'abc'" in m for m in bad)


# ---------------------------------------------------------------------------
# AC [a] / G10 — pause runs in build_runs
# ---------------------------------------------------------------------------


def test_ac_a_explicit_pause_ms(tmp_path: Path) -> None:
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    runs = _build("a<|pause:500|>b", cache, index)
    assert [r.kind for r in runs] == ["audio", "pause", "audio"]
    assert runs[0].text == "  a  "
    assert runs[1].ms == 500
    assert runs[1].text == ""
    assert runs[2].text == "  b  "


def test_ac_a_bare_pause_defaults(tmp_path: Path) -> None:
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    runs = _build("a<|pause|>b", cache, index)
    assert runs[1].ms == DEFAULT_PAUSE_MS
    assert runs[1].text == ""


def test_ac_c_audio_double_space_pad_pause_unwrapped(tmp_path: Path) -> None:
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    runs = _build("hello<|pause:100|>world<|pause|>!", cache, index)
    assert [(r.kind, r.ms) for r in runs] == [
        ("audio", None),
        ("pause", 100),
        ("audio", None),
        ("pause", DEFAULT_PAUSE_MS),
        ("audio", None),
    ]
    for run in runs:
        if run.kind == "audio":
            assert run.text.startswith("  ")
            assert run.text.endswith("  ")
            assert run.ms is None
        else:
            assert run.text == ""  # never wrapped
            assert isinstance(run.ms, int)
            assert run.ms >= 0


# G10/G13 — a well-formed pause marker is a recognized pass-through: it must
# not trigger the "unknown or bare" warning (the pause module owns value
# validation; G13 warns only for genuinely unknown markers).
def test_pause_markers_never_warn_as_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(markers, "_warned_unknown", set())
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    with caplog.at_level(logging.WARNING):
        runs = _build("a<|pause:500|>b<|pause|>", cache, index)
    assert [r.kind for r in runs] == ["audio", "pause", "audio", "pause"]
    assert runs[1].ms == 500
    assert runs[3].ms == DEFAULT_PAUSE_MS
    warned = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "unknown or bare" in r.getMessage()
    ]
    assert warned == []


# ---------------------------------------------------------------------------
# Ellipsis -> pause (default on): ... / … in raw text map to a 250 ms pause
# run. The conversion happens per chunk BEFORE scan_markers (convert -> scan
# -> split), so the injected <|pause|> is split out by _PAUSE_RE like an
# explicit marker.
# ---------------------------------------------------------------------------


def test_ellipsis_pause_default_maps_to_pause_run(tmp_path: Path) -> None:
    # Given "A... B" with the default ellipsis_pause=True, when built, then
    # the dots become <|pause|> before scanning and yield a real 250 ms
    # pause run between two audio runs; neither the dots nor the marker
    # leak into the audio text.
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    runs = _build("A... B", cache, index)
    assert [r.kind for r in runs] == ["audio", "pause", "audio"]
    assert runs[1].ms == DEFAULT_PAUSE_MS
    assert runs[1].text == ""
    assert "..." not in runs[0].text
    assert "<|pause|>" not in runs[0].text
    # Exact G5 wrap: the space the user typed after "A" (before the
    # converted marker) survives normalize, which never strips ends.
    assert [r.text for r in runs] == ["  A   ", "", "   B  "]


def test_ellipsis_pause_false_keeps_ellipses_literal(tmp_path: Path) -> None:
    # Given "A... B" with ellipsis_pause=False (the escape hatch), when
    # built, then a single audio run keeps the dots literal and no pause
    # marker is injected anywhere.
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    runs = _build("A... B", cache, index, ellipsis_pause=False)
    assert [r.kind for r in runs] == ["audio"]
    assert "<|pause|>" not in runs[0].text
    assert "..." in runs[0].text
    assert runs[0].text == "  A... B  "


def test_ellipsis_pause_leading_ellipsis_pause_then_audio(tmp_path: Path) -> None:
    # Given "...A" (the ellipsis at the very start), when built with the
    # default, then the first run is the 250 ms pause and the second is
    # the audio "A" (the chunker strips the chunk's leading space; the
    # space after the marker survives normalize).
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    runs = _build("...A", cache, index)
    assert [(r.kind, r.ms) for r in runs] == [("pause", DEFAULT_PAUSE_MS), ("audio", None)]
    assert runs[0].text == ""
    assert runs[1].text == "   A  "


def test_ellipsis_pause_before_marker_still_splits(tmp_path: Path) -> None:
    # Given "A...<|voice:x|> B", when built, then the injected pause still
    # splits the run even when a marker immediately follows the ellipsis
    # (the converter re-joins marker spans verbatim, so the voice marker
    # is scanned as a marker, not broken into literal text).
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    runs = _build("A...<|voice:x|> B", cache, index)
    assert [r.kind for r in runs] == ["audio", "pause", "audio"]
    assert runs[1].ms == DEFAULT_PAUSE_MS
    assert runs[1].text == ""


# ---------------------------------------------------------------------------
# G9 — emoji-only chunks after strip/describe
# ---------------------------------------------------------------------------


def test_g9_strip_emoji_only_chunk_dropped(tmp_path: Path) -> None:
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    assert _build("🥵", cache, index, emoji_mode="strip") == []


def test_g9_describe_emoji_kept(tmp_path: Path) -> None:
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    runs = _build("🥵", cache, index, emoji_mode="describe")
    assert len(runs) == 1
    assert runs[0].kind == "audio"
    assert runs[0].text == f"  {_emoji_name('🥵')}  "


def test_g9_strip_with_surrounding_text_kept(tmp_path: Path) -> None:
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    runs = _build("hi 🥵", cache, index, emoji_mode="strip")
    assert len(runs) == 1
    assert runs[0].text == "  hi   "


# ---------------------------------------------------------------------------
# G12 — per-segment processing order: normalize -> emoji -> expand
# ---------------------------------------------------------------------------


def test_g12_normalize_before_emoji_before_expand(tmp_path: Path) -> None:
    # The html entity becomes the contraction key only after normalize, so
    # expansion can fire only if normalize ran first; the emoji name proves
    # the describe step ran between them.
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    runs = _build("don&rsquo;t 😂", cache, index, expand_contractions=True)
    assert [r.text for r in runs] == [f"  do not {_emoji_name('😂')}  "]


def test_g12_expansion_gate_off_leaves_contraction(tmp_path: Path) -> None:
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    runs = _build("don&rsquo;t", cache, index, expand_contractions=False)
    assert [r.text for r in runs] == ["  don't  "]


# ---------------------------------------------------------------------------
# AC [b] / D9 — mixed markers yield ordered runs with per-run state
# ---------------------------------------------------------------------------


def test_ac_b_mixed_markers_ordered_runs_with_state_attribution(
    tmp_path: Path, patches: Patches, caplog: pytest.LogCaptureFixture
) -> None:
    index = _make_index(
        tmp_path, {"alba": {"speaker_en.wav": b"a", "speaker_fr.wav": b"b", "whisper_fr.wav": b"w"}}
    )
    # Capture the resolved paths BEFORE build_runs: the first loads write
    # .safetensors sidecars and <rescan|> re-scans the index, so a post-hoc
    # index.get would prefer the sidecars over the .wav files the runs
    # actually loaded.
    speaker_en = str(index.get("alba", "en"))
    speaker_fr = str(index.get("alba", "fr"))
    whisper_fr = str(index.get("alba", "fr", "whisper"))
    calls = _spy(index)  # D9: a provided index is used as-is
    cache, _, _ = _make_models()
    with caplog.at_level(logging.ERROR):
        runs = _build(
            "one <|voice:alba|> two <|lang:fr|> three <|style:whisper|> four <|rescan|> five",
            cache,
            index,
        )
    assert {p.name for p in patches.exports} == {
        "speaker_en.safetensors",
        "speaker_fr.safetensors",
        "whisper_fr.safetensors",
    }

    # D9: a provided index is used as-is — no scan here; only <rescan> fires,
    # via reload(). (The initial scan happened inside _make_index, before the
    # spy was attached, so the spy sees zero scans.)
    assert calls == {"scan": 0, "reload": 1}
    assert [r.kind for r in runs] == ["audio"] * 4
    assert [r.language for r in runs] == ["en", "en", "fr", "fr"]
    assert [r.voice_id for r in runs] == [None, "alba", "alba", "alba"]
    assert [r.style for r in runs] == [None, None, None, "whisper"]
    assert [r.state for r in runs] == [
        ("builtin",),
        ("prompt", "english", speaker_en),
        ("prompt", "french_24l", speaker_fr),
        ("prompt", "french_24l", whisper_fr),
    ]
    assert [r.text for r in runs] == ["  one   ", "   two   ", "   three   ", "   four  five  "]


def test_d9_provided_index_never_rescanned_without_rescan(tmp_path: Path) -> None:
    index = _make_index(tmp_path, {"alba": {"speaker_en.wav": b"a"}})
    calls = _spy(index)
    cache, _, _ = _make_models()
    runs = _build("hello", cache, index)
    assert runs[0].text == "  hello  "
    assert calls == {"scan": 0, "reload": 0}


def test_d9_none_index_built_from_voices_dir_and_scanned_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "v"
    (root / "alba").mkdir(parents=True)
    (root / "alba" / "speaker_en.wav").write_bytes(b"a")
    calls = {"scan": 0}
    seen: list[VoicePackIndex] = []
    original_scan = VoicePackIndex.scan

    def spy_scan(self: VoicePackIndex) -> None:
        calls["scan"] += 1
        seen.append(self)
        original_scan(self)

    monkeypatch.setattr(VoicePackIndex, "scan", spy_scan)
    cache, _, _ = _make_models()
    runs = _build("<|voice:alba|> hi", cache, None, voices_dir=root)
    assert calls["scan"] == 1
    speaker = str(seen[0].get("alba", "en"))
    assert runs[0].state == ("prompt", "english", speaker)


def test_voices_dir_none_falls_back_to_voices_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "voices-root"
    (root / "alba").mkdir(parents=True)
    (root / "alba" / "speaker_en.wav").write_bytes(b"a")
    monkeypatch.setattr(paths, "VOICES_ROOT", root)
    seen: list[VoicePackIndex] = []
    original_scan = VoicePackIndex.scan

    def spy_scan(self: VoicePackIndex) -> None:
        seen.append(self)
        original_scan(self)

    monkeypatch.setattr(VoicePackIndex, "scan", spy_scan)
    cache, _, _ = _make_models()
    runs = _build("<|voice:alba|> hi", cache, None)  # voices_dir=None
    speaker = str(seen[0].get("alba", "en"))
    assert runs[0].state == ("prompt", "english", speaker)


# ---------------------------------------------------------------------------
# D5 / R3 — default style and newline placement
# ---------------------------------------------------------------------------


def test_d5_default_style_first_run_reset_at_newline(tmp_path: Path) -> None:
    index = _make_index(tmp_path, {"alba": {"speaker_en.wav": b"a", "whisper_en.wav": b"w"}})
    cache, _, _ = _make_models()
    runs = _build("hi\nmore", cache, index, default_voice="alba", default_style="whisper")
    speaker = str(index.get("alba", "en"))
    whisper = str(index.get("alba", "en", "whisper"))
    assert [r.state for r in runs] == [
        ("prompt", "english", whisper),
        ("prompt", "english", speaker),
    ]
    assert [r.style for r in runs] == ["whisper", None]
    assert [r.voice_id for r in runs] == ["alba", "alba"]
    assert [r.text for r in runs] == ["  hi  ", "  \nmore  "]


def test_newline_flushes_styled_buffer_and_starts_new_run(tmp_path: Path) -> None:
    index = _make_index(tmp_path, {"alba": {"speaker_en.wav": b"a", "whisper_en.wav": b"w"}})
    cache, _, _ = _make_models()
    runs = _build("<|voice:alba|><|style:whisper|> hi\nmore", cache, index)
    speaker = str(index.get("alba", "en"))
    whisper = str(index.get("alba", "en", "whisper"))
    assert [r.text for r in runs] == ["   hi  ", "  \nmore  "]
    assert [r.style for r in runs] == ["whisper", None]
    assert runs[0].state == ("prompt", "english", whisper)
    assert runs[1].state == ("prompt", "english", speaker)


# ---------------------------------------------------------------------------
# R18 — a language switch splits the run, never a mixed state
# ---------------------------------------------------------------------------


def test_r18_lang_switch_splits_into_two_runs(tmp_path: Path) -> None:
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    runs = _build("one<|lang:fr|>two", cache, index)
    assert len(runs) == 2
    assert [r.language for r in runs] == ["en", "fr"]
    assert runs[0].state == ("builtin",)
    assert runs[1].state == ("builtin",)
    assert runs[0].state is not runs[1].state  # re-derived, never mixed
    assert [r.text for r in runs] == ["  one  ", "  two  "]


# ---------------------------------------------------------------------------
# G13 — unknown / bare markers stay literal (warned once each)
# ---------------------------------------------------------------------------


def test_g13_unknown_and_bare_markers_stay_literal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(markers, "_warned_unknown", set())
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    with caplog.at_level(logging.WARNING):
        runs = _build("hi <|bogus:q|> there <|voice|>", cache, index)
    assert runs[0].text == "  hi <|bogus:q|> there <|voice|>  "
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 2  # one per distinct raw marker
    assert any("<|bogus:q|>" in m for m in warned)
    assert any("<|voice|>" in m for m in warned)


# ---------------------------------------------------------------------------
# G6 — a failing voice degrades to the built-in state, never raises
# ---------------------------------------------------------------------------


def test_failing_voice_degrades_to_builtin_without_raising(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    index = _make_index(tmp_path, {"failvoice": {"speaker_en.wav": b"x"}})
    cache, _, _ = _make_models()
    with caplog.at_level(logging.ERROR):
        runs = _build("<|voice:failvoice|> hello", cache, index)
    assert len(runs) == 1
    assert runs[0].state == ("builtin",)
    # the space the user typed after the marker is preserved by normalize
    assert runs[0].text == "   hello  "
    assert any("using built-in" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# R8 — one voice across many chunks loads its state once
# ---------------------------------------------------------------------------


def test_r8_same_voice_across_chunks_loaded_once(tmp_path: Path) -> None:
    index = _make_index(tmp_path, {"alba": {"speaker_en.wav": b"a"}})
    cache, models, loads = _make_models()
    runs = _build("alpha.\n\nbeta.", cache, index, default_voice="alba")
    assert len(runs) == 2
    speaker = str(index.get("alba", "en"))
    assert [r.state for r in runs] == [("prompt", "english", speaker)] * 2
    assert len(models["english"].prompt_sources) == 1  # no per-run reload
    assert loads == ["english"]


# ---------------------------------------------------------------------------
# R22 / D12 — numbers:spell is a v1 no-op (one warning per process)
# ---------------------------------------------------------------------------


def test_numbers_spell_param_warns_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(pipeline, "_warned_numbers_spell", False)
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    with caplog.at_level(logging.WARNING):
        first = _build("hello", cache, index, numbers_spell=True)
        second = _build("world", cache, index, numbers_spell=True)
    assert [r.text for r in first] == ["  hello  "]
    assert [r.text for r in second] == ["  world  "]
    warned = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING
        and "numbers:spell is not implemented in v1" in r.getMessage()
    ]
    assert len(warned) == 1  # once per process, not once per build_runs call


def test_numbers_spell_marker_warns_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(pipeline, "_warned_numbers_spell", False)
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    with caplog.at_level(logging.WARNING):
        runs = _build("hello <|numbers:spell|> world", cache, index)
    # the spaces around the removed marker survive normalization
    assert [r.text for r in runs] == ["  hello  world  "]
    warned = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING
        and "numbers:spell is not implemented in v1" in r.getMessage()
    ]
    assert len(warned) == 1


# ---------------------------------------------------------------------------
# Misc — empty input, light import
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   \n  "])
def test_empty_or_whitespace_input_yields_no_runs(tmp_path: Path, text: str) -> None:
    cache, _, _ = _make_models()
    index = _make_index(tmp_path, {})
    assert _build(text, cache, index) == []


def test_import_light_no_torch_or_pocket_tts() -> None:
    code = (
        "import preprocessing, sys;"
        "assert callable(preprocessing.build_runs);"
        "assert 'torch' not in sys.modules;"
        "assert 'pocket_tts' not in sys.modules;"
        "print('light import OK')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=_PROJECT_ROOT, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "light import OK" in result.stdout
