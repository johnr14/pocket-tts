"""Todo 5 — ``eval_harness.synthesize_for_sample``: per-sample synthesis driver.

Fully offline: a local fake model (the test_cli.py / conftest.py FakeModel
pattern, extended with the streaming surface ``tts_run`` drives — conftest's
own ``FakeModel`` only carries the resolver surface, and the suite's
convention is per-file local fakes) is wired into
``synthesize.MODEL_CACHE`` via monkeypatch, so no model is ever downloaded
or loaded. Header assertions read the WAV with the stdlib ``wave`` module.
"""

from __future__ import annotations

import logging
import re
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pocket_tts_stream.eval_harness import synthesize
from pocket_tts_stream.model_cache import ModelCache

# The conftest FakeModel's chunk schedule for one audio run: 4800 samples
# (200 ms at the 24 kHz sink rate), constant 0.5 -> int16 16383.
_CHUNK_SAMPLES = 4800
_TAIL_SAMPLES = 4800  # StreamingWAVWriter's 200 ms finalize tail
_T8_PCM_VALUE = 16383  # 0.5 * 32767, truncated


class _TensorLike:
    """Mimics the torch.Tensor surface pocket-tts' stream yields."""

    def __init__(self, values: list[float]) -> None:
        self._values = values

    def detach(self) -> _TensorLike:
        return self

    def cpu(self) -> _TensorLike:
        return self

    def numpy(self) -> np.ndarray:
        return np.array(self._values, dtype=np.float32)


class FakeModel:
    """conftest.py's FakeModel plus the streaming surface ``tts_run`` calls.

    ``get_state_for_audio_prompt`` satisfies the marker resolver (records
    every prompt source); ``generate_audio_stream`` satisfies the streaming
    executor (records every call, yields one fixed chunk).
    """

    def __init__(self, language: str) -> None:
        self.language = language
        self.flow_lm = object()
        self.prompt_sources: list[Any] = []
        self.calls: list[dict[str, object]] = []

    def get_state_for_audio_prompt(
        self, audio_conditioning: Any, truncate: bool = False
    ) -> tuple[str, ...]:
        self.prompt_sources.append(audio_conditioning)
        return ("prompt", self.language, str(audio_conditioning))

    def generate_audio_stream(self, **kwargs: object) -> Any:
        self.calls.append(dict(kwargs))
        yield _TensorLike([0.5] * _CHUNK_SAMPLES)


def _fake_cache(models: dict[str, FakeModel]) -> tuple[ModelCache, list[str]]:
    """A ``ModelCache`` whose fake loader returns the pre-made model per language."""
    loads: list[str] = []

    def loader(**kwargs: object) -> FakeModel:
        language = str(kwargs["language"])
        loads.append(language)
        return models[language]

    return ModelCache(loader=loader, now=lambda: 0.0), loads


def _wire(monkeypatch: pytest.MonkeyPatch, models: dict[str, FakeModel]) -> list[str]:
    """Inject the fake-backed cache as ``synthesize.MODEL_CACHE``; return the loads log."""
    cache, loads = _fake_cache(models)
    monkeypatch.setattr(synthesize, "MODEL_CACHE", cache)
    return loads


def _write_sample(path: Path) -> None:
    """A tiny valid 16-bit mono WAV (10 ms of silence), the CLI voice-file shape."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x00\x00" * 240)


def test_writes_24k_mono_wav_in_created_parent_dirs(tmp_path, monkeypatch) -> None:
    sample = tmp_path / "corpus" / "sample.wav"
    _write_sample(sample)
    model = FakeModel("english_2026-04_24l")
    loads = _wire(monkeypatch, {"english_2026-04_24l": model})
    # A nested caller-chosen location: the function creates the parents.
    out = tmp_path / "run" / "audio" / "sample.wav"

    returned = synthesize.synthesize_for_sample(sample, "Hello world.", out_wav=out)

    assert returned == out
    assert out.exists()
    with wave.open(str(out)) as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 24000
        # spoken samples + the 200 ms finalize tail -> ~0.4 s total
        assert w.getnframes() == _CHUNK_SAMPLES + _TAIL_SAMPLES
        assert abs(w.getnframes() / 24000 - 0.4) < 0.01
        first = np.frombuffer(w.readframes(1), dtype=np.int16)
    assert int(first[0]) == _T8_PCM_VALUE  # the fake's samples reach the sink unchanged
    # The sample resolved as --voice (same a->b->c: a local path source).
    assert model.prompt_sources == [str(sample)]
    # G5: the run text arrives pre-padded from build_runs (the sole entry).
    assert model.calls[0]["text_to_generate"] == "  Hello world.  "
    # R16(4): the default language's model loaded exactly once — the
    # executor's tts_run get is a cache hit, not a reload.
    assert loads == ["english_2026-04_24l"]


def test_missing_sample_raises_naming_path_before_any_model_load(tmp_path, monkeypatch) -> None:
    missing = tmp_path / "nope.wav"
    loads = _wire(monkeypatch, {"english_2026-04_24l": FakeModel("english_2026-04_24l")})
    out = tmp_path / "audio" / "nope.wav"

    with pytest.raises(FileNotFoundError, match=re.escape(str(missing))):
        synthesize.synthesize_for_sample(missing, "Hello", out_wav=out)

    assert loads == []  # the cache was never touched
    assert not out.exists()


def test_unusable_runs_become_silence_never_an_exception(tmp_path, monkeypatch) -> None:
    """A model that cannot load: runs skip as silence (tts_run contract), pause stays."""
    sample = tmp_path / "sample.wav"
    _write_sample(sample)
    loads: list[str] = []

    def failing_loader(**kwargs: object) -> FakeModel:
        loads.append(str(kwargs["language"]))
        raise ValueError("boom")

    monkeypatch.setattr(
        synthesize, "MODEL_CACHE", ModelCache(loader=failing_loader, now=lambda: 0.0)
    )
    out = tmp_path / "audio" / "sample.wav"

    # "A... B" -> audio / pause(250 ms) / audio; both audio runs are unusable
    # (the resolver keeps no state) -> only the pause's 6000 samples land.
    returned = synthesize.synthesize_for_sample(sample, "A... B", out_wav=out)

    assert returned == out
    # Exactly one load attempt: ModelCache.get wrapped the failure into a
    # ModelLoadError, the resolver caught it (kept no state) and never raised.
    assert loads == ["english_2026-04_24l"]
    with wave.open(str(out)) as w:
        assert w.getnframes() == 6000 + _TAIL_SAMPLES
        frames = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    assert np.all(frames == 0)  # silence, not an exception


def test_seed_applied_once_per_sample_default_zero(tmp_path, monkeypatch) -> None:
    seeded: list[int] = []
    monkeypatch.setattr("torch.manual_seed", lambda value: seeded.append(value))
    sample = tmp_path / "sample.wav"
    _write_sample(sample)
    _wire(monkeypatch, {"english_2026-04_24l": FakeModel("english_2026-04_24l")})

    synthesize.synthesize_for_sample(sample, "Hello", out_wav=tmp_path / "audio" / "a.wav")
    synthesize.synthesize_for_sample(sample, "Hello", seed=7, out_wav=tmp_path / "audio" / "b.wav")

    assert seeded == [0, 7]  # exactly one seed per sample; the default is 0


def test_shared_cache_reused_across_samples(tmp_path, monkeypatch) -> None:
    sample = tmp_path / "sample.wav"
    _write_sample(sample)
    model = FakeModel("english_2026-04_24l")
    loads = _wire(monkeypatch, {"english_2026-04_24l": model})

    synthesize.synthesize_for_sample(sample, "Hello", out_wav=tmp_path / "audio" / "a.wav")
    # Language normalization (CLI parity): a padded / mixed-case name maps
    # to the same cache entry — still no second load.
    synthesize.synthesize_for_sample(
        sample, "World", language="  ENGLISH_2026-04_24L ", out_wav=tmp_path / "audio" / "b.wav"
    )

    assert loads == ["english_2026-04_24l"]  # loaded once, reused by both samples
    assert (tmp_path / "audio" / "a.wav").exists()
    assert (tmp_path / "audio" / "b.wav").exists()


class NoisyModel(FakeModel):
    """FakeModel that also emits the two upstream generation-health warnings."""

    def generate_audio_stream(self, **kwargs: object) -> Any:
        upstream = logging.getLogger("pocket_tts.models.tts_model")
        upstream.warning(
            "Maximum generation length reached without EOS, this very often indicates an error."
        )
        upstream.warning("Chunk has 51 tokens (max 50), generation may skip words: '... '")
        yield from super().generate_audio_stream(**kwargs)


def test_warnings_mapping_counts_upstream_generation_warnings(tmp_path, monkeypatch) -> None:
    sample = tmp_path / "sample.wav"
    _write_sample(sample)
    _wire(monkeypatch, {"english_2026-04_24l": NoisyModel("english_2026-04_24l")})

    counts: dict = {}
    synthesize.synthesize_for_sample(sample, "Hello", out_wav=tmp_path / "a.wav", warnings=counts)

    assert counts == {"no_eos": 1, "skipped_words": 1}
    # The counter is detached: no handler leaks into the next sample, and an
    # unrelated warning on the same logger is not counted.
    assert not any(
        isinstance(h, synthesize._WarningCounter) for h in logging.getLogger("pocket_tts").handlers
    )


def test_warnings_omitted_leaves_counts_untouched(tmp_path, monkeypatch) -> None:
    sample = tmp_path / "sample.wav"
    _write_sample(sample)
    _wire(monkeypatch, {"english_2026-04_24l": NoisyModel("english_2026-04_24l")})

    synthesize.synthesize_for_sample(sample, "Hello", out_wav=tmp_path / "a.wav")


# --- per-run chunk_stats (todo 2) ---


def test_chunk_stats_single_audio_run(tmp_path, monkeypatch) -> None:
    sample = tmp_path / "sample.wav"
    _write_sample(sample)
    _wire(monkeypatch, {"english_2026-04_24l": FakeModel("english_2026-04_24l")})
    stats: list = []

    synthesize.synthesize_for_sample(
        sample, "Hello world.", out_wav=tmp_path / "a.wav", chunk_stats=stats
    )

    # 4800 samples / 24000 Hz = 0.2 s; constant 0.5 amplitude -> rms 0.5.
    assert stats == [
        {"index": 0, "kind": "audio", "seconds": 0.2, "rms": 0.5, "text": "Hello world."}
    ]


def test_chunk_stats_pause_entry_between_audio_runs(tmp_path, monkeypatch) -> None:
    sample = tmp_path / "sample.wav"
    _write_sample(sample)
    _wire(monkeypatch, {"english_2026-04_24l": FakeModel("english_2026-04_24l")})
    stats: list = []

    synthesize.synthesize_for_sample(
        sample, "A... B", out_wav=tmp_path / "a.wav", chunk_stats=stats
    )

    # The ellipsis pause is 250 ms (default) x 24 samples/ms = 0.25 s, rms 0.0,
    # empty text; the audio runs keep their stripped run texts.
    assert stats == [
        {"index": 0, "kind": "audio", "seconds": 0.2, "rms": 0.5, "text": "A"},
        {"index": 1, "kind": "pause", "seconds": 0.25, "rms": 0.0, "text": ""},
        {"index": 2, "kind": "audio", "seconds": 0.2, "rms": 0.5, "text": "B"},
    ]


def test_chunk_stats_skipped_run_records_zeroes(tmp_path, monkeypatch) -> None:
    """A failing model load: runs skip as silence, stats record 0.0 s / 0.0 rms."""
    sample = tmp_path / "sample.wav"
    _write_sample(sample)

    def failing_loader(**kwargs: object) -> FakeModel:
        raise ValueError("boom")

    monkeypatch.setattr(
        synthesize, "MODEL_CACHE", ModelCache(loader=failing_loader, now=lambda: 0.0)
    )
    stats: list = []

    synthesize.synthesize_for_sample(
        sample, "A... B", out_wav=tmp_path / "a.wav", chunk_stats=stats
    )

    assert stats == [
        {"index": 0, "kind": "audio", "seconds": 0.0, "rms": 0.0, "text": "A"},
        {"index": 1, "kind": "pause", "seconds": 0.25, "rms": 0.0, "text": ""},
        {"index": 2, "kind": "audio", "seconds": 0.0, "rms": 0.0, "text": "B"},
    ]


def test_chunk_stats_omitted_changes_nothing(tmp_path, monkeypatch) -> None:
    """The default call (no arg) stays byte-identical to a stats-free run."""
    sample = tmp_path / "sample.wav"
    _write_sample(sample)
    _wire(monkeypatch, {"english_2026-04_24l": FakeModel("english_2026-04_24l")})

    synthesize.synthesize_for_sample(sample, "Hello", out_wav=tmp_path / "a.wav")
    plain = (tmp_path / "a.wav").read_bytes()
    synthesize.synthesize_for_sample(sample, "Hello", out_wav=tmp_path / "b.wav", chunk_stats=[])
    assert (tmp_path / "b.wav").read_bytes() == plain


def test_best_fast_changes_audio_bytes_length_preserved(tmp_path, monkeypatch) -> None:
    """--best-fast applies the mono DSP chain: different bytes, same shape."""
    sample = tmp_path / "sample.wav"
    _write_sample(sample)
    _wire(monkeypatch, {"english_2026-04_24l": FakeModel("english_2026-04_24l")})

    synthesize.synthesize_for_sample(sample, "Hello world.", out_wav=tmp_path / "plain.wav")
    plain = (tmp_path / "plain.wav").read_bytes()
    synthesize.synthesize_for_sample(
        sample, "Hello world.", out_wav=tmp_path / "dsp.wav", best_fast=True
    )
    dsp = (tmp_path / "dsp.wav").read_bytes()

    assert dsp != plain
    with wave.open(str(tmp_path / "dsp.wav")) as w:
        assert w.getnchannels() == 1
        assert w.getframerate() == 24000
        assert w.getnframes() == _CHUNK_SAMPLES + _TAIL_SAMPLES
        first = np.frombuffer(w.readframes(1), dtype=np.int16)
    assert int(first[0]) != _T8_PCM_VALUE


def test_run_lines_collected_in_cli_format(tmp_path, monkeypatch) -> None:
    """run_lines fills one CLI --print-chunks line per run, in run order."""
    sample = tmp_path / "sample.wav"
    _write_sample(sample)
    _wire(monkeypatch, {"english_2026-04_24l": FakeModel("english_2026-04_24l")})
    lines: list = []

    synthesize.synthesize_for_sample(
        sample, "Hello world.", out_wav=tmp_path / "a.wav", run_lines=lines
    )

    assert len(lines) == 1
    assert lines[0].startswith("run: ('english_2026-04_24l', ")
    assert lines[0].endswith(", None, '  Hello world.  ')")


def test_run_lines_pause_format(tmp_path, monkeypatch) -> None:
    """Pause runs render as `pause: Nms` between the audio run lines."""
    sample = tmp_path / "sample.wav"
    _write_sample(sample)
    _wire(monkeypatch, {"english_2026-04_24l": FakeModel("english_2026-04_24l")})
    lines: list = []

    synthesize.synthesize_for_sample(
        sample, "A... B", out_wav=tmp_path / "a.wav", run_lines=lines
    )

    assert len(lines) == 3
    assert lines[0].startswith("run: (")
    assert lines[1] == "pause: 250ms"
    assert lines[2].startswith("run: (")


def test_run_lines_omitted_changes_nothing(tmp_path, monkeypatch) -> None:
    """The default call (no arg) stays byte-identical to a run-lines run."""
    sample = tmp_path / "sample.wav"
    _write_sample(sample)
    _wire(monkeypatch, {"english_2026-04_24l": FakeModel("english_2026-04_24l")})

    synthesize.synthesize_for_sample(sample, "Hello", out_wav=tmp_path / "a.wav")
    plain = (tmp_path / "a.wav").read_bytes()
    synthesize.synthesize_for_sample(sample, "Hello", out_wav=tmp_path / "b.wav", run_lines=[])
    assert (tmp_path / "b.wav").read_bytes() == plain
