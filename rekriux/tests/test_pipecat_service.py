"""T14 — ``PocketTTSService``: pipecat ``TTSService`` over build_runs + ModelCache.

Exactly the three spec tests for sub-server.md T14 ([a]–[c]).

Fully offline: the fake model (T11/T10 pattern) records every
``generate_audio_stream`` call and yields a tensor-like chunk; ``ModelCache``
gets a fake loader; voice packs are zero-byte files in ``tmp_path``; the two
lazily imported pocket-tts entry points the resolver calls (``init_states``
and ``export_model_state``) are patched. No network, no real model.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# The repo is a virtual (unpacked) uv project until T12 adds a build-system, so
# the project root is not on sys.path when the bare `pytest` script runs. Add
# it before importing the package under test. (T12's install / T17's conftest
# will supersede this; the guard makes it harmless either way.)
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.utils.asyncio.task_manager import TaskManager

from pocket_tts_stream import paths
from pocket_tts_stream.model_cache import ModelCache
from pocket_tts_stream.pipecat_postproc import TtsDspProcessor
from pocket_tts_stream.postproc import OFFLINE_STAGE_DEPS, PostprocConfig
from pocket_tts_stream.server import PocketTTSService
from pocket_tts_stream.state import VoicePackIndex

# How long the [b] fake holds its worker thread inside generate_audio_stream.
HOLD_SECONDS = 0.3


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _TensorLike:
    """Mimics the torch.Tensor surface pocket-tts' stream yields (detach/cpu/numpy)."""

    def __init__(self, values: list[float]) -> None:
        self._values = values

    def detach(self) -> _TensorLike:
        return self

    def cpu(self) -> _TensorLike:
        return self

    def numpy(self) -> np.ndarray:
        return np.array(self._values, dtype=np.float32)


class FakeModel:
    """Stand-in for a loaded TTS model; records prompt-state and stream calls.

    ``get_state_for_audio_prompt`` returns a distinct sentinel tuple per
    source and raises for any source whose path contains "failvoice". When
    built with a ``hold`` event, each ``generate_audio_stream`` call holds its
    worker thread for ``HOLD_SECONDS`` (for the [b] serialization test) and
    records the interval.
    """

    def __init__(self, language: str, hold: threading.Event | None = None) -> None:
        self.language = language
        self.flow_lm = object()
        self.sample_rate = paths.DEFAULT_SINK_RATE
        self._hold = hold
        self.prompt_sources: list = []
        self.calls: list[dict[str, object]] = []
        self.intervals: list[tuple[float, float]] = []

    def get_state_for_audio_prompt(self, audio_conditioning: Any) -> tuple[str, ...]:
        key = str(audio_conditioning)
        if "failvoice" in key:
            raise ValueError(f"simulated decode failure for {key}")
        self.prompt_sources.append(audio_conditioning)
        return ("prompt", self.language, key)

    def generate_audio_stream(self, **kwargs: object) -> Iterator[_TensorLike]:
        """One chunk per call (T11 pattern); holds the worker if armed."""
        self.calls.append(dict(kwargs))
        if self._hold is not None:
            start = time.monotonic()
            self._hold.wait(HOLD_SECONDS)
            self.intervals.append((start, time.monotonic()))
        yield _TensorLike([0.0, -1.0, 1.0])


class Patches:
    """Call records for the two patched pocket-tts entry points."""

    def __init__(self) -> None:
        self.init_calls: list = []
        self.exports: list[Path] = []


@pytest.fixture(autouse=True)
def patches(monkeypatch: pytest.MonkeyPatch) -> Patches:
    """Patch ``init_states`` (returns a fresh builtin state) and
    ``export_model_state`` (writes a placeholder file) so no real model load
    or sidecar happens (T10 pattern)."""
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
    *, hold: threading.Event | None = None, failing: dict[str, Exception] | None = None
) -> tuple[Any, dict[str, FakeModel], list[str]]:
    """A ``ModelCache`` loader returning one ``FakeModel`` per language."""
    models: dict[str, FakeModel] = {}
    loads: list[str] = []

    def loader(**kwargs: object) -> FakeModel:
        language = str(kwargs["language"])
        loads.append(language)
        if failing and language in failing:
            raise failing[language]
        return models.setdefault(language, FakeModel(language, hold=hold))

    return loader, models, loads


def _make_index(tmp_path: Path, files: dict[str, dict[str, bytes]]) -> VoicePackIndex:
    """Build a voice tree ``{voice_id: {relative file: bytes}}`` and scan it."""
    root = tmp_path / "voices"
    for voice_id, rels in files.items():
        voice_dir = root / voice_id
        voice_dir.mkdir(parents=True)
        for rel, content in rels.items():
            path = voice_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    index = VoicePackIndex(root)
    index.scan()
    return index


def _empty_index(tmp_path: Path) -> VoicePackIndex:
    """A scanned index over an empty (but existing) voice tree."""
    root = tmp_path / "voices"
    root.mkdir(parents=True)
    index = VoicePackIndex(root)
    index.scan()
    return index


def _make_service(index: VoicePackIndex, loader: Any) -> PocketTTSService:
    return PocketTTSService(ModelCache(loader=loader, now=lambda: 0.0), index)


async def _setup(service: PocketTTSService) -> None:
    """Drive the pipeline ``setup()`` so the sink sample rate is set (24 kHz)."""
    await service.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=TaskManager(),
            pipeline_worker=None,
            audio_out_sample_rate=paths.DEFAULT_SINK_RATE,
        )
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_a_local_voicepack_state_wins_over_predefined(tmp_path: Path) -> None:
    """[a] ``<|voice:alba|>`` resolves to alba's voice-pack state (the index
    beats the predefined alba's built-in state), FR synthesizes with it, and
    the emitted frame is int16 mono 24 kHz stamped with the context id."""
    index = _make_index(tmp_path, {"alba": {"speaker_fr.wav": b""}})
    loader, models, loads = _make_loader()
    service = _make_service(index, loader)
    await _setup(service)

    frames = [f async for f in service.run_tts("<|lang:fr|><|voice:alba|> hi", "ctx-a")]

    fr = models["french_24l"]
    # The FR model synthesized exactly once, with alba's state from the index.
    assert len(fr.calls) == 1
    call = fr.calls[0]
    wav = tmp_path / "voices" / "alba" / "speaker_fr.wav"
    assert call["model_state"] == ("prompt", "french_24l", str(wav))
    # G5: run.text is the processed fragment wrapped in double spaces
    # ("  " + fragment + "  "); the fragment keeps its own leading space
    # (the one after the marker), so it is 2+1 leading / 2 trailing here.
    assert call["text_to_generate"] == "   hi  "
    assert call["max_tokens"] == 50
    assert call["frames_after_eos"] is None
    assert call["copy_state"] is True
    # The default EN model was loaded for the initial state but never
    # synthesized; both loads went through the shared cache.
    assert models["english"].calls == []
    assert loads == ["english", "french_24l"]
    # Exactly one audio frame: int16 mono 24 kHz, stamped with the context id.
    assert len(frames) == 1
    frame = frames[0]
    assert isinstance(frame, TTSAudioRawFrame)
    assert frame.sample_rate == 24000
    assert frame.num_channels == 1
    assert frame.context_id == "ctx-a"
    assert np.frombuffer(frame.audio, dtype=np.int16).tolist() == [0, -32767, 32767]


async def test_b_concurrent_runs_on_one_model_are_serialized(tmp_path: Path) -> None:
    """[b] Two concurrent runs sharing the default EN model cannot
    interleave: the per-language lock is held across each whole stream, and
    the shared ModelCache loads the model exactly once (R10)."""
    hold = threading.Event()
    index = _empty_index(tmp_path)
    loader, models, loads = _make_loader(hold=hold)
    service = _make_service(index, loader)
    await _setup(service)

    async def drain(context_id: str) -> list[Frame]:
        return [f async for f in service.run_tts("hello", context_id)]

    first, second = await asyncio.gather(drain("c1"), drain("c2"))

    assert len(first) == 1 and len(second) == 1
    # The shared ModelCache loaded the EN model exactly once (R10).
    assert loads == ["english"]
    en = models["english"]
    assert len(en.calls) == 2
    (s1, e1), (s2, e2) = sorted(en.intervals)
    # Each run actually held its worker thread (anti-vacuous).
    assert e1 - s1 >= 0.25 and e2 - s2 >= 0.25
    # No overlap: the second run started only after the first one finished.
    assert s2 >= e1 - 1e-9


async def test_c_unusable_model_yields_error_frame(tmp_path: Path) -> None:
    """[c] A loader failure means no usable state: ``run_tts`` yields an
    ``ErrorFrame`` (G8) — never a raw traceback — and synthesizes nothing."""
    index = _empty_index(tmp_path)
    loader, models, loads = _make_loader(failing={"english": ValueError("simulated load failure")})
    service = _make_service(index, loader)
    await _setup(service)

    frames = [f async for f in service.run_tts("hi", "ctx-c")]

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert frames[0].error  # G8: the ErrorFrame carries a non-empty reason
    # Nothing was ever loaded or synthesized.
    assert models == {}
    assert loads == ["english"]


# ---------------------------------------------------------------------------
# T6 — TtsDspProcessor: realtime mono DSP post-processing
# ---------------------------------------------------------------------------


class _CaptureProcessor(FrameProcessor):
    """Records every frame it receives (direct mode; a pipeline end point)."""

    def __init__(self, name: str) -> None:
        super().__init__(name=name, enable_direct_mode=True)
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self.frames.append(frame)


def _dsp_processor(**overrides: Any) -> TtsDspProcessor:
    """A ``TtsDspProcessor`` over ``PostprocConfig(**overrides)``."""
    return TtsDspProcessor(config=PostprocConfig(**overrides))


def _sine(amp: float = 0.5, hz: float = 1000.0, n: int = 1024) -> np.ndarray:
    """``n`` float32 samples of a ``hz`` sine at ``amp`` peak (24 kHz)."""
    t = np.arange(n) / paths.DEFAULT_SINK_RATE
    return (amp * np.sin(2.0 * np.pi * hz * t)).astype(np.float32)


def _audio_frame(
    samples: np.ndarray,
    *,
    context_id: str = "ctx",
    num_channels: int = 1,
    sample_rate: int = paths.DEFAULT_SINK_RATE,
) -> TTSAudioRawFrame:
    """Float [-1, 1] samples as an int16 ``TTSAudioRawFrame`` (the _pcm16 convention)."""
    shaped = samples if num_channels == 1 else np.stack((samples, samples), axis=1)
    pcm = np.rint(np.clip(shaped, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    return TTSAudioRawFrame(
        audio=pcm, sample_rate=sample_rate, num_channels=num_channels, context_id=context_id
    )


def _pcm(frame: Frame) -> np.ndarray:
    """A frame's int16 payload as a numpy view (test-side decode)."""
    assert isinstance(frame, TTSAudioRawFrame)
    return np.frombuffer(frame.audio, dtype=np.int16)


def _wire(processor: TtsDspProcessor) -> tuple[_CaptureProcessor, _CaptureProcessor]:
    """Capture processors on both sides: audio flows downstream, errors upstream."""
    upstream, downstream = _CaptureProcessor("capture-up"), _CaptureProcessor("capture-down")
    upstream.link(processor)
    processor.link(downstream)
    return upstream, downstream


async def test_t6_dsp_changes_audio_when_enabled() -> None:
    """The default (all stages on) processor actually alters the samples."""
    processor = _dsp_processor()
    upstream, downstream = _wire(processor)
    payload = _sine()

    await processor.process_frame(_audio_frame(payload), FrameDirection.DOWNSTREAM)

    assert len(downstream.frames) == 1
    out = _pcm(downstream.frames[0]).astype(np.float32) / 32767.0
    assert out.size == payload.size
    # A 1 kHz sine at 0.5 peak is leveled down (~RMS 0.10 target), so the
    # change is far above any rounding noise — not a one-LSB vacuous diff.
    assert not np.array_equal(out, payload)
    assert float(np.max(np.abs(out - payload))) > 0.1
    assert upstream.frames == []


async def test_t6_disabled_dsp_is_a_passthrough() -> None:
    """Every stage off -> the int16 payload round-trips exactly."""
    processor = _dsp_processor(dcblock=False, hpf=False, level=False, clip=False, limit=False)
    _upstream, downstream = _wire(processor)
    payload = np.random.default_rng(7).uniform(-1.0, 1.0, 1024).astype(np.float32)

    await processor.process_frame(_audio_frame(payload), FrameDirection.DOWNSTREAM)

    assert len(downstream.frames) == 1
    assert np.array_equal(_pcm(downstream.frames[0]), _pcm(_audio_frame(payload)))


async def test_t6_metadata_is_preserved() -> None:
    """sample_rate / num_channels / context_id survive processing untouched."""
    processor = _dsp_processor()
    _upstream, downstream = _wire(processor)
    frame = _audio_frame(_sine(), context_id="ctx-meta", sample_rate=48000)

    await processor.process_frame(frame, FrameDirection.DOWNSTREAM)

    out = downstream.frames[0]
    assert isinstance(out, TTSAudioRawFrame)
    assert out.sample_rate == 48000
    assert out.num_channels == 1
    assert out.context_id == "ctx-meta"
    assert len(out.audio) == len(frame.audio)


async def test_t6_latency_under_5ms_per_frame() -> None:
    """Per-frame processing stays inside the 5 ms realtime budget (logged)."""
    processor = _dsp_processor()
    _upstream, _downstream = _wire(processor)
    frame = _audio_frame(_sine())
    times_ms: list[float] = []

    for _ in range(30):
        start = time.perf_counter()
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        times_ms.append((time.perf_counter() - start) * 1000.0)

    print(
        f"TtsDspProcessor latency over {len(times_ms)} frames x {frame.num_frames} samples "
        f"@ {frame.sample_rate} Hz: mean {sum(times_ms) / len(times_ms):.3f} ms, "
        f"max {max(times_ms):.3f} ms (budget 5 ms)"
    )
    assert max(times_ms) < 5.0


async def test_t6_empty_audio_frame_passes_through_and_pipeline_stays_alive() -> None:
    """An empty (0 ms pause) frame is forwarded untouched; the DSP keeps working."""
    processor = _dsp_processor()
    upstream, downstream = _wire(processor)
    empty = _audio_frame(np.zeros(0, dtype=np.float32), context_id="ctx-empty")

    await processor.process_frame(empty, FrameDirection.DOWNSTREAM)
    assert downstream.frames == [empty]
    assert upstream.frames == []

    await processor.process_frame(_audio_frame(_sine()), FrameDirection.DOWNSTREAM)
    assert isinstance(downstream.frames[1], TTSAudioRawFrame)
    assert len(downstream.frames[1].audio) > 0


async def test_t6_stereo_frame_is_refused_and_pipeline_stays_alive() -> None:
    """A stereo frame yields an upstream ErrorFrame and is never emitted downstream."""
    processor = _dsp_processor()
    upstream, downstream = _wire(processor)

    stereo = _audio_frame(_sine(), num_channels=2, context_id="ctx-stereo")
    await processor.process_frame(stereo, FrameDirection.DOWNSTREAM)

    assert downstream.frames == []
    assert len(upstream.frames) == 1
    error = upstream.frames[0]
    assert isinstance(error, ErrorFrame)
    assert error.error
    assert "2 channels" in error.error

    await processor.process_frame(_audio_frame(_sine()), FrameDirection.DOWNSTREAM)
    assert len(downstream.frames) == 1
    assert isinstance(downstream.frames[0], TTSAudioRawFrame)


async def test_t6_from_preset_best_warns_and_skips_slow_stages(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """from_preset("best") enables the DSP chain and warn-and-skips each offline stage."""
    with caplog.at_level(logging.WARNING, logger="pocket_tts_stream.pipecat_postproc"):
        best = TtsDspProcessor.from_preset("best")
    skipped = " | ".join(record.getMessage() for record in caplog.records)
    for stage in OFFLINE_STAGE_DEPS:
        assert stage in skipped
    assert "skip" in skipped

    assert isinstance(best, TtsDspProcessor)
    assert best._config == PostprocConfig()

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="pocket_tts_stream.pipecat_postproc"):
        fast = TtsDspProcessor.from_preset("best-fast")
    assert caplog.records == []
    assert fast._config == PostprocConfig()

    with pytest.raises(ValueError, match="unknown postproc preset"):
        TtsDspProcessor.from_preset("nope")
