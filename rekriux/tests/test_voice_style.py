"""T7 — marker scanning + voice/style/language state resolution (ACs a-h).

Offline by construction: ``ModelCache`` gets a fake loader, and the two
pocket-tts entry points the resolver calls lazily (``init_states`` and
``export_model_state``) are patched with recording fakes, so no model is
downloaded or loaded and no real sidecar is written. The fake "export"
materialises a placeholder file so a ``VoicePackIndex`` re-scan can find the
"exported" sidecar (AC f).
"""

from __future__ import annotations

import logging
import sys
import wave
from pathlib import Path
from typing import Any

import pytest

# The repo is a virtual (unpacked) uv project, so the project root is not on
# sys.path when `uv run pytest` runs. Add it before importing the packages
# under test (T12's install / T17's conftest will supersede this).
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from pocket_tts_stream.model_cache import ModelCache
from pocket_tts_stream.state import VoicePackIndex
from preprocessing import markers
from preprocessing.markers import (
    Event,
    MarkerEvent,
    MarkerResolver,
    MarkerState,
    NewlineEvent,
    TextEvent,
    scan_markers,
)

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeModel:
    """Stand-in for a loaded TTS model; records every prompt-state request."""

    def __init__(self, language: str) -> None:
        self.language = language
        self.flow_lm = object()
        self.prompt_sources: list[Any] = []
        self.prompt_states: list[dict[str, Any]] = []

    def get_state_for_audio_prompt(
        self, audio_conditioning: Any, truncate: bool = False
    ) -> dict[str, Any]:
        state = {"model": self, "source": audio_conditioning}
        self.prompt_sources.append(audio_conditioning)
        self.prompt_states.append(state)
        return state


class Patches:
    """Call records for the two patched pocket-tts entry points."""

    def __init__(self) -> None:
        self.init_calls: list[Any] = []
        self.exports: list[Path] = []


@pytest.fixture(autouse=True)
def patches(monkeypatch: pytest.MonkeyPatch) -> Patches:
    """Patch ``init_states`` and ``export_model_state`` with recording fakes.

    The fake export also materialises a placeholder file so the index
    re-scan (AC f) can find the "exported" sidecar.
    """
    import pocket_tts
    from pocket_tts.modules import stateful_module

    p = Patches()

    def fake_init_states(model: Any, batch_size: int, sequence_length: int) -> dict[str, Any]:
        p.init_calls.append((model, batch_size, sequence_length))
        return {"builtin_of": model}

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
    """A ``ModelCache`` loader returning one ``FakeModel`` per resolved language.

    ``failing`` maps resolved language names to the exception the loader
    raises for them (AC h).
    """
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


def _make_cache(loader: Any) -> ModelCache:
    return ModelCache(loader=loader, now=lambda: 0.0)


def _make_resolver(index: VoicePackIndex, loader: Any, **kwargs: Any) -> MarkerResolver:
    return MarkerResolver(_make_cache(loader), index, **kwargs)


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


def reconstruct(events: list[Event]) -> str:
    """Join events back into text: ``text`` / ``\\n`` / the marker's raw form."""
    parts: list[str] = []
    for event in events:
        if isinstance(event, TextEvent):
            parts.append(event.text)
        elif isinstance(event, NewlineEvent):
            parts.append("\n")
        else:
            parts.append(event.raw)
    return "".join(parts)


# ---------------------------------------------------------------------------
# [a] local voice resolves; unknown id degrades to built-in + ERROR
# ---------------------------------------------------------------------------


def test_a_voice_resolves_local_or_builtin(
    tmp_path: Path, patches: Patches, caplog: pytest.LogCaptureFixture
) -> None:
    # Given a pack with alba/speaker_en.wav and an EN resolver without a voice,
    # when <|voice:alba|> is applied,
    # then the EN model serves the speaker_en.wav state
    index = _make_index(tmp_path, {"alba": {"speaker_en.wav": b"a"}})
    loader, models, _ = _make_loader()
    resolver = _make_resolver(index, loader, default_language="en")
    en = models["english"]

    state = resolver.apply(scan_markers("<|voice:alba|>")[0])
    assert state.active_language == "en"
    assert state.current_voice_id == "alba"
    assert state.active_style is None
    assert en.prompt_sources == [index.get("alba", "en")]
    assert state.active_state is en.prompt_states[-1]

    # when an unknown voice id is requested,
    # then the built-in state is used, an ERROR is logged, nothing raises
    with caplog.at_level(logging.ERROR):
        state2 = resolver.apply(scan_markers("<|voice:ghost|>")[0])
    assert state2.active_state == {"builtin_of": en.flow_lm}
    assert (en.flow_lm, 1, 1) in patches.init_calls
    assert any("unknown voice 'ghost'" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# [b] style cascades: style file -> base file (LRU) -> built-in
# ---------------------------------------------------------------------------


def test_b_style_cascades_to_base_then_builtin(
    tmp_path: Path, patches: Patches, caplog: pytest.LogCaptureFixture
) -> None:
    # Given alba with speaker_fr.wav and whisper_fr.wav and an FR resolver,
    # when a voice, a style, a missing style, and a missing voice+style
    # are applied in turn,
    # then the style file loads, the missing style falls back to the base
    # file served from the LRU, and the missing voice degrades to built-in
    index = _make_index(tmp_path, {"alba": {"speaker_fr.wav": b"a", "whisper_fr.wav": b"w"}})
    loader, models, _ = _make_loader()
    resolver = _make_resolver(index, loader, default_language="fr")
    fr = models["french_24l"]
    speaker = index.get("alba", "fr")
    whisper = index.get("alba", "fr", "whisper")

    events = scan_markers(
        "<|voice:alba|><|style:whisper|><|style:loud|><|voice:ghost|><|style:loud|>"
    )
    with caplog.at_level(logging.ERROR):
        base = resolver.apply(events[0])
        assert base.current_voice_id == "alba"
        assert base.active_style is None
        assert fr.prompt_sources == [speaker]
        assert base.active_state is fr.prompt_states[0]

        styled = resolver.apply(events[1])
        assert styled.active_style == "whisper"
        assert fr.prompt_sources == [speaker, whisper]

        # a missing style falls back to the base voice, served from the LRU
        fallback = resolver.apply(events[2])
        assert fallback.active_style is None
        assert fr.prompt_sources == [speaker, whisper]

        # a voice absent from the pack and not predefined degrades to built-in
        ghost = resolver.apply(events[3])
        assert (fr.flow_lm, 1, 1) in patches.init_calls

        # ... and a style on that missing voice degrades to the same state
        ghost2 = resolver.apply(events[4])
        assert ghost2.active_state is ghost.active_state
        assert any("unknown voice 'ghost'" in r.getMessage() for r in caplog.records)
        assert any(
            "style 'loud' not found for voice 'ghost'" in r.getMessage() for r in caplog.records
        )


# ---------------------------------------------------------------------------
# [c] newline reverts the style, voice persists; control flags are tracked
# ---------------------------------------------------------------------------


def test_c_newline_reverts_style_and_tracks_control_flags(
    tmp_path: Path, patches: Patches, caplog: pytest.LogCaptureFixture
) -> None:
    # Given an EN alba with a whisper_en style, when a voice, control tags,
    # and two styled segments separated by newlines stream through,
    # then each text segment carries its section's state, the style reverts
    # to the base after every newline while the voice persists (R7/D5),
    # and the set_emoji/expansion/normalizer/numbers flags are tracked
    index = _make_index(tmp_path, {"alba": {"speaker_en.wav": b"a", "whisper_en.wav": b"w"}})
    loader, models, _ = _make_loader()
    resolver = _make_resolver(index, loader, default_language="en")
    en = models["english"]

    text = (
        "<|voice:alba|><|set_emoji:strip|><|expansion:on|>"
        "<|expansion:maybe|><|normalizer:off|> hi\n"
        "<|style:whisper|><|numbers:spell|> bye\nmore"
    )
    events = scan_markers(text)
    with caplog.at_level(logging.WARNING):
        states = [resolver.apply(event) for event in events]
    by_text: dict[str, MarkerState] = {}
    for event, state in zip(events, states):
        if isinstance(event, TextEvent):
            by_text[event.text] = state

    hi, bye, more = by_text[" hi"], by_text[" bye"], by_text["more"]

    # "hi" was generated with the alba base state and the control flags set
    assert hi.active_state is en.prompt_states[0]
    assert hi.active_style is None
    assert hi.emoji_mode == "strip"
    assert hi.expand_on is True
    assert hi.normalize_on is False
    assert hi.numbers_spell is False

    # "bye" uses the style state; "more" (after the newline) the base again
    assert bye.active_state is en.prompt_states[1]
    assert bye.active_style == "whisper"
    assert bye.numbers_spell is True
    assert more.active_state is hi.active_state
    assert more.active_style is None
    assert more.current_voice_id == "alba"

    # an invalid control value warns and keeps the previous value
    assert any("expansion expects on or off" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# [d] lang switch re-derives under the new model, never the old state
# ---------------------------------------------------------------------------


def test_d_lang_switch_rederives_under_new_model(tmp_path: Path, patches: Patches) -> None:
    # Given an EN resolver without a voice (a built-in state),
    # when <|lang:fr|> is applied,
    # then the state is re-derived under the FR model, never the EN one (R18)
    index = _make_index(tmp_path, {})
    loader, models, loads = _make_loader()
    resolver = _make_resolver(index, loader, default_language="en")
    en_state = resolver.state.active_state

    state = resolver.apply(scan_markers("<|lang:fr|>")[0])
    assert state.active_language == "fr"
    assert state.active_state is not en_state
    assert state.active_state == {"builtin_of": models["french_24l"].flow_lm}
    assert [c[0] for c in patches.init_calls] == [
        models["english"].flow_lm,
        models["french_24l"].flow_lm,
    ]
    assert loads == ["english", "french_24l"]


# ---------------------------------------------------------------------------
# [e] unknown language code keeps the previous language
# ---------------------------------------------------------------------------


def test_e_unknown_lang_code_keeps_previous(
    tmp_path: Path, patches: Patches, caplog: pytest.LogCaptureFixture
) -> None:
    # Given an EN resolver with alba active,
    # when <|lang:zz|> is applied,
    # then the previous language and state are kept, an ERROR is logged,
    # and no other model is loaded (R14)
    index = _make_index(tmp_path, {"alba": {"speaker_en.wav": b"a"}})
    loader, _, loads = _make_loader()
    resolver = _make_resolver(index, loader, default_language="en", default_voice="alba")
    before = resolver.state

    with caplog.at_level(logging.ERROR):
        after = resolver.apply(scan_markers("<|lang:zz|>")[0])

    assert after.active_language == "en"
    assert after.active_state is before.active_state
    assert after.current_voice_id == "alba"
    assert any("unknown language 'zz'" in r.getMessage() for r in caplog.records)
    assert loads == ["english"]


# ---------------------------------------------------------------------------
# [f] sidecar exported next to the source, read back, never cross-language
# ---------------------------------------------------------------------------


def test_f_sidecar_export_readback_never_cross_language(tmp_path: Path, patches: Patches) -> None:
    # Given an FR resolver for alba (speaker_fr.wav and speaker_en.wav in the
    # pack), when the voice loads, the language switches to EN, the index is
    # rescanned, and it switches back to FR,
    # then one sidecar was exported next to each local source, the EN load
    # used its own source (never the FR sidecar), and the FR load after the
    # rescan read the precomputed state back without exporting again (R8)
    index = _make_index(tmp_path, {"alba": {"speaker_en.wav": b"a", "speaker_fr.wav": b"b"}})
    loader, models, _ = _make_loader()
    resolver = _make_resolver(index, loader, default_language="fr")
    speaker_fr = index.get("alba", "fr")
    speaker_en = index.get("alba", "en")
    assert speaker_fr is not None
    assert speaker_en is not None

    for event in scan_markers("<|voice:alba|><|lang:en|><|rescan|><|lang:fr|>"):
        resolver.apply(event)

    fr = models["french_24l"]
    en = models["english"]

    assert [p.relative_to(tmp_path) for p in patches.exports] == [
        Path("voices/alba/speaker_fr.safetensors"),
        Path("voices/alba/speaker_en.safetensors"),
    ]
    assert (tmp_path / "voices/alba/speaker_fr.safetensors").is_file()
    assert (tmp_path / "voices/alba/speaker_en.safetensors").is_file()
    # FR loaded the wav first; after the rescan it read the sidecar back
    assert fr.prompt_sources == [speaker_fr, speaker_fr.with_suffix(".safetensors")]
    # the EN load of the same voice used its own source, never the FR sidecar
    assert en.prompt_sources == [speaker_en]
    assert len(patches.exports) == 2


# ---------------------------------------------------------------------------
# [g] markers never nest; bare/unknown markers stay literal (warned once)
# ---------------------------------------------------------------------------


def test_g_markers_never_nest_and_unknown_stay_literal(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Given a marker embedded inside another marker's payload,
    # when scanned,
    # then only the inner well-formed marker is recognised, the outer
    # fragments stay literal, and the events reconstruct the input (G1);
    # bare/unknown markers stay literal too, each warned once (G13)
    monkeypatch.setattr(markers, "_warned_unknown", set())

    text = "<|voice:<|set_emoji:strip|>|>"
    events = scan_markers(text)
    assert events == [
        TextEvent("<|voice:"),
        MarkerEvent("set_emoji", "strip", "<|set_emoji:strip|>"),
        TextEvent("|>"),
    ]
    assert reconstruct(events) == text
    assert not any(e.tag == "voice" for e in events if isinstance(e, MarkerEvent))

    with caplog.at_level(logging.WARNING):
        scan_markers("<|voice|> x <|bogus:q|>")
        scan_markers("<|voice|> y <|bogus:q|>")
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2  # one per distinct marker, not per occurrence

    for sample in (
        "plain text",
        "<|voice:alba|> hi\n<|style:whisper|> bye",
        "a\n\nb",
        "<|voice|> x <|bogus:q|>",
        "<|rescan|><|set_emoji:keep|>",
        "<|style:|> tail",
    ):
        assert reconstruct(scan_markers(sample)) == sample


# ---------------------------------------------------------------------------
# [h] lang switch whose model load fails keeps the previous state
# ---------------------------------------------------------------------------


def test_h_lang_load_failure_keeps_previous(
    tmp_path: Path, patches: Patches, caplog: pytest.LogCaptureFixture
) -> None:
    # Given an EN resolver with alba active and a loader that fails for FR,
    # when <|lang:fr|> is applied,
    # then the EN language and state are kept and an ERROR is logged —
    # the ModelLoadError never escapes (G11/G13)
    index = _make_index(tmp_path, {"alba": {"speaker_en.wav": b"a"}})
    loader, _, _ = _make_loader(failing={"french_24l": ValueError("no 24-layer French model")})
    resolver = _make_resolver(index, loader, default_language="en", default_voice="alba")
    before = resolver.state

    with caplog.at_level(logging.ERROR):
        after = resolver.apply(scan_markers("<|lang:fr|>")[0])

    assert after.active_language == "en"
    assert after.active_state is before.active_state
    assert after.current_voice_id == "alba"
    assert any("keeping 'en'" in r.getMessage() for r in caplog.records)
    assert any("french_24l" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# T25 — the CLI and the pipecat service consume the SAME build_runs
# ---------------------------------------------------------------------------


def test_t25_cli_and_service_share_build_runs(
    shared_model_cache: ModelCache, shared_voicepack_index: VoicePackIndex
) -> None:
    """T25 — the CLI and the pipecat service consume the same ``build_runs``.

    (1) Identity: ``cli.build_runs``, ``server.build_runs`` and
        ``pipeline.build_runs`` are the exact same function object — the single
        source of truth, never a forked copy.
    (2) Behavior: a mixed-marker input mapped through the CLI's argument shape
        (explicit ``chunk_mode``/``max_chars``) and the service's shape
        (omitting them for ``build_runs``'s defaults) yields identical ordered
        ``(kind, language, voice_id, style, text)`` runs.
    """
    from pocket_tts_stream import cli, server
    from preprocessing import pipeline

    # (1) identity — no forked copy of the shared pipeline
    assert cli.build_runs is pipeline.build_runs
    assert server.build_runs is pipeline.build_runs

    text = "<|lang:fr|>Bonjour <|pause:250ms|> <|lang:en|>goodbye"
    # CLI argument shape (cli.py:generate) — the spec's positional order plus
    # the explicit chunk_mode/max_chars the CLI passes to build_runs.
    runs_cli = cli.build_runs(
        text,
        None,
        None,
        "en",
        None,
        False,
        shared_model_cache,
        shared_voicepack_index,
        "describe",
        True,
        chunk_mode="paragraph",
        max_chars=120,
    )
    # Service argument shape (server.py:run_tts) — identical args, but it omits
    # chunk_mode/max_chars, letting build_runs fall back to its own defaults.
    runs_svc = server.build_runs(
        text,
        None,
        None,
        "en",
        None,
        False,
        shared_model_cache,
        shared_voicepack_index,
        "describe",
        True,
    )

    def sig(runs: list) -> list[tuple]:
        return [(r.kind, r.language, r.voice_id, r.style, r.text) for r in runs]

    # (2) the two entry-point shapes agree on the exact run sequence
    assert sig(runs_cli) == sig(runs_svc)

    # Structural sanity (non-vacuous): a pause and a lang switch both took
    # effect in the shared output.
    kinds = [r.kind for r in runs_cli]
    assert "pause" in kinds
    audio = [r for r in runs_cli if r.kind == "audio"]
    assert len(audio) >= 2
    assert audio[0].language != audio[-1].language  # the lang switch changed it


# ---------------------------------------------------------------------------
# [i-k] voice-ref clip hook: >30 s refs are conditioned on a temp cut file
# ---------------------------------------------------------------------------

_CLIP_FIXTURES = Path(__file__).parent / "fixtures" / "voice_clip"


def _patch_spy(
    monkeypatch: pytest.MonkeyPatch,
    model: FakeModel,
    on_call: Any = None,
    failure: Exception | None = None,
) -> list[Any]:
    """Wrap a fake model's ``get_state_for_audio_prompt`` with a recording spy.

    ``on_call`` runs with the argument before the fake body (used to inspect
    the temp file while it still exists); ``failure`` replaces the body with
    a raise.
    """
    original = model.get_state_for_audio_prompt
    seen: list[Any] = []

    def spy(audio_conditioning: Any, truncate: bool = False) -> dict[str, Any]:
        seen.append(audio_conditioning)
        if failure is not None:
            raise failure
        if on_call is not None:
            on_call(audio_conditioning)
        return original(audio_conditioning, truncate)

    monkeypatch.setattr(model, "get_state_for_audio_prompt", spy, raising=False)
    return seen


def test_i_overlong_ref_clipped_at_silence(
    tmp_path: Path,
    patches: Patches,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Given a pack voice whose source is the 31 s silence fixture,
    # when <|voice:long|> is applied,
    # then the model is conditioned on a temp Path holding the clipped
    # 676800 frames (the 28.2 s silence-region end), the temp file is deleted
    # after the state is built, the pack source is untouched, and exactly one
    # clip WARNING names the original source and both sample counts
    monkeypatch.setattr("preprocessing.voice_clip._warned_sources", set())
    index = _make_index(
        tmp_path, {"long": {"speaker_en.wav": (_CLIP_FIXTURES / "long_silence.wav").read_bytes()}}
    )
    loader, models, _ = _make_loader()
    resolver = _make_resolver(index, loader, default_language="en")
    en = models["english"]
    source = index.get("long", "en")
    assert source is not None

    frames: list[int] = []

    def on_call(arg: Any) -> None:
        with wave.open(str(arg), "rb") as w:
            frames.append(int(w.getnframes()))

    seen = _patch_spy(monkeypatch, en, on_call=on_call)

    with caplog.at_level(logging.WARNING):
        state = resolver.apply(scan_markers("<|voice:long|>")[0])

    assert state.active_state is en.prompt_states[-1]
    [conditioning] = seen
    assert isinstance(conditioning, Path)
    assert conditioning != source
    assert frames == [676800]  # end of the 27.8-28.2 s silence pocket
    assert not conditioning.exists()  # temp deleted in finally after conditioning
    assert source.exists()  # the pack's original audio is untouched
    clip_warns = [r for r in caplog.records if r.name == "preprocessing.voice_clip"]
    assert len(clip_warns) == 1
    assert clip_warns[0].levelno == logging.WARNING
    text = clip_warns[0].getMessage()
    assert repr(source) in text
    assert "744000 samples (31.0s); clipped to 676800 samples (28.2s)" in text


def test_j_short_ref_passes_through_unchanged(
    tmp_path: Path,
    patches: Patches,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Given a pack voice whose source is the 10 s fixture,
    # when <|voice:alba|> is applied,
    # then the model receives the ORIGINAL source object (identity, not a
    # copy) and no clip warning fires
    monkeypatch.setattr("preprocessing.voice_clip._warned_sources", set())
    index = _make_index(
        tmp_path, {"alba": {"speaker_en.wav": (_CLIP_FIXTURES / "short_10s.wav").read_bytes()}}
    )
    loader, models, _ = _make_loader()
    resolver = _make_resolver(index, loader, default_language="en")
    en = models["english"]
    source = index.get("alba", "en")
    assert source is not None
    seen = _patch_spy(monkeypatch, en)

    with caplog.at_level(logging.WARNING):
        resolver.apply(scan_markers("<|voice:alba|>")[0])

    assert en.prompt_sources == [source]
    assert seen == [source]
    assert seen[0] is source
    assert not [r for r in caplog.records if r.name == "preprocessing.voice_clip"]


def test_k_clipped_conditioning_failure_degrades_to_builtin(
    tmp_path: Path,
    patches: Patches,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Given a >30 s pack voice and a model whose conditioning raises on the
    # temp path,
    # when <|voice:long|> is applied,
    # then G13 degrades to the built-in state exactly as before, the failure
    # is logged, and the temp file is still deleted (finally)
    index = _make_index(
        tmp_path, {"long": {"speaker_en.wav": (_CLIP_FIXTURES / "long_silence.wav").read_bytes()}}
    )
    loader, models, _ = _make_loader()
    resolver = _make_resolver(index, loader, default_language="en")
    en = models["english"]
    seen = _patch_spy(monkeypatch, en, failure=ValueError("simulated conditioning failure"))

    with caplog.at_level(logging.ERROR):
        state = resolver.apply(scan_markers("<|voice:long|>")[0])

    assert state.active_state == {"builtin_of": en.flow_lm}
    assert (en.flow_lm, 1, 1) in patches.init_calls
    [conditioning] = seen
    assert isinstance(conditioning, Path)
    assert not conditioning.exists()
    assert any(
        "loading voice state" in r.getMessage() and "long" in r.getMessage()
        for r in caplog.records
        if r.levelno == logging.ERROR
    )


# ---------------------------------------------------------------------------
# [l-q] todo 7 — hook-level integration: sidecar / URL / predefined / threads
# ---------------------------------------------------------------------------


def test_l_overlong_pack_voice_without_sidecar_clips_and_exports_from_clipped_state(
    tmp_path: Path, patches: Patches, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given a pack voice whose >30 s source has NO sidecar yet,
    # when <|voice:long|> is applied,
    # then the model is conditioned on the clipped temp path and the sidecar
    # is exported afterwards FROM THE CLIPPED STATE (the state built for the
    # temp file), so the cached sidecar never carries the over-long audio
    monkeypatch.setattr("preprocessing.voice_clip._warned_sources", set())
    index = _make_index(
        tmp_path, {"long": {"speaker_en.wav": (_CLIP_FIXTURES / "long_silence.wav").read_bytes()}}
    )
    loader, models, _ = _make_loader()
    resolver = _make_resolver(index, loader, default_language="en")
    en = models["english"]
    source = index.get("long", "en")
    assert source is not None

    frames: list[int] = []

    def on_call(arg: Any) -> None:
        with wave.open(str(arg), "rb") as w:
            frames.append(int(w.getnframes()))

    seen = _patch_spy(monkeypatch, en, on_call=on_call)

    # Re-record the export entry point with the STATE it receives (the autouse
    # ``patches`` fixture only records the destination path).
    import pocket_tts

    exported: list[tuple[Any, Path]] = []

    def fake_export(state: Any, dest: Any) -> None:
        exported.append((state, Path(dest)))

    monkeypatch.setattr(pocket_tts, "export_model_state", fake_export)

    resolver.apply(scan_markers("<|voice:long|>")[0])

    [conditioning] = seen
    assert isinstance(conditioning, Path)
    assert frames == [676800]  # clipped at the 28.2 s silence-region end
    assert not conditioning.exists()  # temp deleted after conditioning
    # the sidecar was exported next to the pack source, from the state that
    # was built FOR THE TEMP PATH (not from any full-length state)
    [exported_state, exported_dest] = exported[0]
    assert exported_dest == source.with_suffix(".safetensors")
    assert exported_state is en.prompt_states[-1]
    assert en.prompt_states[-1]["source"] is conditioning


def test_m_preexisting_sidecar_bypasses_clipping_m1_overlong_sidecars_serve_unchanged(
    tmp_path: Path,
    patches: Patches,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Given the same >30 s pack voice WITH a pre-existing sidecar,
    # when <|voice:long|> is applied,
    # then the model receives the SIDECAR path unchanged (identity) and no
    # clip warning fires — M1: over-long sidecars bypass clipping; sidecars
    # exported from pre-change full-length audio keep serving until deleted
    index = _make_index(
        tmp_path,
        {
            "long": {
                "speaker_en.wav": (_CLIP_FIXTURES / "long_silence.wav").read_bytes(),
                "speaker_en.safetensors": b"precomputed",
            }
        },
    )
    loader, models, _ = _make_loader()
    resolver = _make_resolver(index, loader, default_language="en")
    en = models["english"]
    sidecar = index.get("long", "en")
    assert sidecar is not None
    assert sidecar.suffix == ".safetensors"  # the index prefers the sidecar
    seen = _patch_spy(monkeypatch, en)

    with caplog.at_level(logging.WARNING):
        resolver.apply(scan_markers("<|voice:long|>")[0])

    assert seen == [sidecar], (
        "M1: over-long sidecars bypass clipping — the pre-existing sidecar "
        "path must reach the model unchanged (delete the sidecar to re-clip)"
    )
    assert seen[0] is sidecar
    assert not [r for r in caplog.records if r.name == "preprocessing.voice_clip"]
    assert not patches.exports  # sidecar exists -> nothing re-exported


def test_n_url_source_downloaded_then_clipped(
    tmp_path: Path,
    patches: Patches,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Given an hf:// voice source whose download resolves to a local 31 s file,
    # when <|voice:hf://...|> is applied,
    # then download_if_necessary is called with the URL, the model is
    # conditioned on a clipped temp path (676800 frames), and one clip
    # warning names the ORIGINAL URL as its key
    monkeypatch.setattr("preprocessing.voice_clip._warned_sources", set())
    url = "hf://kyutai/tts-voices/long/speaker_en.wav"
    local = tmp_path / "downloaded.wav"
    local.write_bytes((_CLIP_FIXTURES / "long_silence.wav").read_bytes())
    downloads: list[str] = []

    def fake_download(file_path: str) -> Path:
        downloads.append(file_path)
        return local

    monkeypatch.setattr("pocket_tts.utils.utils.download_if_necessary", fake_download)
    index = _make_index(tmp_path, {})
    loader, models, _ = _make_loader()
    resolver = _make_resolver(index, loader, default_language="en")
    en = models["english"]

    frames: list[int] = []

    def on_call(arg: Any) -> None:
        with wave.open(str(arg), "rb") as w:
            frames.append(int(w.getnframes()))

    seen = _patch_spy(monkeypatch, en, on_call=on_call)

    with caplog.at_level(logging.WARNING):
        resolver.apply(scan_markers(f"<|voice:{url}|>")[0])

    assert downloads == [url]
    [conditioning] = seen
    assert isinstance(conditioning, Path)
    assert conditioning != local
    assert frames == [676800]
    assert not conditioning.exists()  # temp deleted after conditioning
    assert local.exists()  # the downloaded file itself is untouched
    clip_warns = [r for r in caplog.records if r.name == "preprocessing.voice_clip"]
    assert len(clip_warns) == 1
    assert repr(url) in clip_warns[0].getMessage()


def test_o_url_download_failure_passes_original_url_through(
    tmp_path: Path,
    patches: Patches,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Given an hf:// voice source whose download raises,
    # when <|voice:hf://...|> is applied,
    # then the ORIGINAL URL string reaches the model unchanged (G13 owns the
    # degradation) and no spurious clip warning fires
    monkeypatch.setattr("preprocessing.voice_clip._warned_sources", set())
    url = "hf://kyutai/tts-voices/broken/speaker_en.wav"

    def failing_download(file_path: str) -> Path:
        raise OSError(f"network down for {file_path}")

    monkeypatch.setattr("pocket_tts.utils.utils.download_if_necessary", failing_download)
    index = _make_index(tmp_path, {})
    loader, models, _ = _make_loader()
    resolver = _make_resolver(index, loader, default_language="en")
    en = models["english"]
    seen = _patch_spy(monkeypatch, en)

    with caplog.at_level(logging.WARNING):
        resolver.apply(scan_markers(f"<|voice:{url}|>")[0])

    assert seen == [url], "download failure must pass the original URL through"
    assert not [r for r in caplog.records if r.name == "preprocessing.voice_clip"]


def test_p_predefined_voice_marker_passes_name_unchanged(
    tmp_path: Path,
    patches: Patches,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Given an empty pack and the predefined marker <|voice:alba|>,
    # when applied,
    # then the model receives the exact name string "alba" (identity — the
    # predefined branch is keyed on the raw str, never a Path) and no clip
    # warning fires
    index = _make_index(tmp_path, {})
    loader, models, _ = _make_loader()
    resolver = _make_resolver(index, loader, default_language="en")
    en = models["english"]
    seen = _patch_spy(monkeypatch, en)

    with caplog.at_level(logging.WARNING):
        resolver.apply(scan_markers("<|voice:alba|>")[0])

    assert seen == ["alba"], "predefined voice names must reach the model as the raw str"
    assert seen[0] == "alba" and seen[0] is not None
    assert not [r for r in caplog.records if r.name == "preprocessing.voice_clip"]


def test_q_concurrent_maybe_clip_source_calls_are_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given two threads calling maybe_clip_source on the SAME long fixture,
    # when both run concurrently,
    # then both clip identically (equal ClipInfo, same clipped frame count)
    # with distinct temp files — no shared-state corruption
    from concurrent.futures import ThreadPoolExecutor

    from preprocessing.voice_clip import maybe_clip_source

    monkeypatch.setattr("preprocessing.voice_clip._warned_sources", set())
    long_wav = _CLIP_FIXTURES / "long_silence.wav"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(maybe_clip_source, [long_wav, long_wav]))

    temps: list[Path] = []
    try:
        (src_a, info_a), (src_b, info_b) = results
        assert info_a == info_b
        assert info_a is not None and info_a.clip_n == 676800 and info_a.orig_n == 744000
        assert src_a != src_b  # distinct temp files, no shared-state corruption
        for src in (src_a, src_b):
            assert isinstance(src, Path)
            with wave.open(str(src), "rb") as w:
                assert int(w.getnframes()) == 676800
            temps.append(src)
    finally:
        for temp in temps:
            temp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# [r-s] todo 8 — byte-identity regression: <=30 s refs are a no-op
# ---------------------------------------------------------------------------


def test_r_short_ref_byte_identity_vs_identity_stub(
    tmp_path: Path, patches: Patches, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given the 10 s fixture as a pack voice, when the voice is loaded once
    # normally and once with the clip hook stubbed to identity,
    # then the model receives the SAME source object both times and the two
    # states are equal — the hook is a no-op for <=30 s refs
    index = _make_index(
        tmp_path, {"alba": {"speaker_en.wav": (_CLIP_FIXTURES / "short_10s.wav").read_bytes()}}
    )
    source = index.get("alba", "en")
    assert source is not None

    loader_a, models_a, _ = _make_loader()
    resolver_a = _make_resolver(index, loader_a, default_language="en")
    state_a = resolver_a.apply(scan_markers("<|voice:alba|>")[0])
    assert models_a["english"].prompt_sources == [source]
    assert models_a["english"].prompt_sources[0] is source

    def identity(src: Any) -> tuple[Any, None]:
        return src, None

    monkeypatch.setattr("preprocessing.voice_clip.maybe_clip_source", identity)
    loader_b, models_b, _ = _make_loader()
    resolver_b = _make_resolver(index, loader_b, default_language="en")
    state_b = resolver_b.apply(scan_markers("<|voice:alba|>")[0])

    assert models_b["english"].prompt_sources == [source]
    assert models_b["english"].prompt_sources[0] is source
    state_obj_a = state_a.active_state
    state_obj_b = state_b.active_state
    assert state_obj_a is not None and state_obj_b is not None
    # the fake state embeds its own model object; compare the rest
    assert {k: v for k, v in state_obj_a.items() if k != "model"} == {
        k: v for k, v in state_obj_b.items() if k != "model"
    }
    assert state_obj_a["source"] is source
    assert state_obj_b["source"] is source


def test_s_boundary_30s_ref_is_identical_through_hook(
    tmp_path: Path,
    patches: Patches,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Given the exactly-30 s fixture (720000 frames = int(30*24000)) as a pack
    # voice, when the voice is loaded,
    # then the hook passes the ORIGINAL source object through unchanged
    # (is-identity) and no clip warning fires
    monkeypatch.setattr("preprocessing.voice_clip._warned_sources", set())
    index = _make_index(
        tmp_path, {"alba": {"speaker_en.wav": (_CLIP_FIXTURES / "boundary_30s.wav").read_bytes()}}
    )
    loader, models, _ = _make_loader()
    resolver = _make_resolver(index, loader, default_language="en")
    en = models["english"]
    source = index.get("alba", "en")
    assert source is not None
    seen = _patch_spy(monkeypatch, en)

    with caplog.at_level(logging.WARNING):
        resolver.apply(scan_markers("<|voice:alba|>")[0])

    assert seen == [source], "an exactly-30 s ref must pass through the hook unchanged"
    assert seen[0] is source
    assert not [r for r in caplog.records if r.name == "preprocessing.voice_clip"]
