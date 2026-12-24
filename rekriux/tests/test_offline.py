"""T4 — the offline postproc seam: WAV-mode per-run buffering and the
pyloudnorm loudness baseline.

The CLI-level tests drive ``cli._write_wav`` / ``cli._write_pcm`` DIRECTLY
(the same convention as the T13/T3 sink tests) with a fake parallel chunk
source, so run boundaries are hand-controlled: the executors fire
``on_run_done`` between runs, and the buffering wrapper must dispatch each
run's WHOLE DSP-processed audio through the offline stages exactly once —
never the whole stream, and never on the ``--pcm-out`` path (the
``generate`` exit-2 guard keeps offline selection away from the streaming
sinks, so a direct ``_write_pcm`` call with an offline plan is the pin for
"no dispatch there").

The ``spy_registry`` fixture isolates OFFLINE_STAGES per test: the real
loudness entry is removed and a spy stage installed, so dispatch is
observable and independent of whether the optional ``pyloudnorm`` extra is
installed in the environment.
"""

from __future__ import annotations

import sys
import wave
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from pocket_tts_stream.model_cache import ModelCache
from pocket_tts_stream.postproc import OFFLINE_STAGES
from pocket_tts_stream.state import Run
from pocket_tts_stream.subtitles import SubtitleWriter

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Fakes (the test_cli.py / conftest conventions, localized here)
# ---------------------------------------------------------------------------


class _TensorLike:
    """Mimics the torch.Tensor surface pocket-tts' stream yields."""

    def __init__(self, values: np.ndarray) -> None:
        self._values = values

    def detach(self) -> _TensorLike:
        return self

    def cpu(self) -> _TensorLike:
        return self

    def numpy(self) -> np.ndarray:
        return np.asarray(self._values, dtype=np.float32)


class _PcmBytes:
    """A fake binary stdout: records written bytes (the _PcmSink shape)."""

    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.fd = 99

    def write(self, data: bytes) -> int:
        self.chunks.append(data)
        return len(data)

    def flush(self) -> None:
        pass

    def fileno(self) -> int:
        return self.fd

    def getvalue(self) -> bytes:
        return b"".join(self.chunks)


class _FakeStdout:
    """Stand-in for ``sys.stdout``; the PCM sink only writes to ``.buffer``."""

    def __init__(self, buffer: _PcmBytes) -> None:
        self.buffer = buffer


class _SpyStage:
    """A fake offline stage: records every call, returns a constant marker."""

    def __init__(self, marker: float = 0.25) -> None:
        self.calls: list[tuple[np.ndarray, int]] = []
        self._marker = marker

    def __call__(self, run_audio: np.ndarray, sample_rate: int) -> np.ndarray:
        self.calls.append((np.asarray(run_audio), sample_rate))
        return np.full(np.asarray(run_audio).size, self._marker, dtype=np.float32)


class _FakeModel:
    """Stand-in for a loaded TTS model yielding one fixed chunk per call."""

    def __init__(self, language: str, chunk: np.ndarray) -> None:
        self._chunk = chunk

    def generate_audio_stream(self, **kwargs: object) -> Iterator[_TensorLike]:
        yield _TensorLike(self._chunk)


def _make_cache(models: dict[str, _FakeModel]) -> ModelCache:
    """A real ``ModelCache`` over a fake loader (satisfies the sink signatures)."""

    def loader(**kwargs: object) -> _FakeModel:
        return models[str(kwargs["language"])]

    return ModelCache(loader=loader, now=lambda: 0.0)


@pytest.fixture
def spy_registry(monkeypatch: pytest.MonkeyPatch) -> _SpyStage:
    """Only the spy stage is registered (the real loudness entry is removed
    for isolation — the offline-subject tests here exercise the DISPATCH
    mechanics, not the real optional stages)."""
    stage = _SpyStage()
    monkeypatch.setitem(OFFLINE_STAGES, "deepfilter", stage)
    return stage


def _fast_plan():
    """The ``--best-fast`` plan (full DSP + stereo, no offline stages)."""
    from pocket_tts_stream import cli

    fast = cli._resolve_postproc_plan(
        pp_flags=(None, None, None, None, None),
        preset_all=True,
        channels=None,
        stereo_mode="dual",
    )
    assert fast is not None
    return fast


def _loudness_plan():
    """A plan selecting only the loudness offline stage (full DSP + stereo).

    The old ``--best`` preset used to select every registered offline stage;
    with the preset dropped, the dispatch mechanics are exercised by building
    the equivalent plan directly.
    """
    from pocket_tts_stream import cli

    return cli._PostprocPlan(
        config=cli.PostprocConfig(dcblock=True, hpf=True, level=True, clip=True, limit=True),
        stereo=True,
        offline=True,
        offline_selection=(("loudness", {}),),
    )


def _fake_source(
    chunks_per_run: list[list[np.ndarray]],
) -> Callable[[Callable[[int, int], None] | None], Iterator[np.ndarray]]:
    """A chunk source delivering ``chunks_per_run`` runs; fires on_run_done
    between runs (where the executors fire it)."""

    def _source(on_run_done: Callable[[int, int], None] | None) -> Iterator[np.ndarray]:
        for index, chunks in enumerate(chunks_per_run):
            yield from chunks
            if on_run_done is not None:
                on_run_done(index, sum(int(np.asarray(c).size) for c in chunks))

    return _source


# ---------------------------------------------------------------------------
# (a) WAV dispatch: one call per run, with the run's WHOLE audio, and the
# stage's output is what lands in the WAV (mono and stereo sinks).
# ---------------------------------------------------------------------------


def test_a_offline_stage_receives_each_whole_run_in_wav_mode(tmp_path, spy_registry) -> None:
    from pocket_tts_stream import cli

    best = cli._resolve_postproc_plan(
        pp_flags=(None, None, None, None, None),
        preset_all=True,
        channels=None,
        stereo_mode="dual",
        pp_deepfilter=True,
    )
    assert best is not None
    sine = np.sin(2.0 * np.pi * 1000.0 * np.arange(240) / 24000.0).astype(np.float32)
    cache = _make_cache({"english": _FakeModel("english", np.zeros(1, dtype=np.float32))})
    out = tmp_path / "out.wav"
    cli._write_wav(
        str(out),
        [],
        cache,
        None,
        50,
        parallel_source=_fake_source(
            [[sine[:120], sine[120:]], [np.full(96, 0.5, dtype=np.float32)]]
        ),
        postproc=best,
    )

    # two runs -> exactly two stage calls; run 0 arrived as two 120-sample
    # chunks but reached the stage as ONE 240-sample array (whole-run buffer)
    assert len(spy_registry.calls) == 2
    audio, rate = spy_registry.calls[0]
    assert audio.shape == (240,)
    assert audio.dtype == np.float32
    assert rate == 24000
    assert not np.array_equal(audio, sine)  # the DSP chain processed it first
    second, _ = spy_registry.calls[1]
    assert second.shape == (96,)

    # the stage's output (a 0.25 constant) is what the WAV holds
    # (--best implies stereo: the sink writes dual-mono L/R pairs)
    with wave.open(str(out)) as w:
        assert w.getnchannels() == 2
        assert w.getframerate() == 24000
        assert w.getnframes() == 240 + 96 + 4800  # runs + the 200 ms tail
        first = np.frombuffer(w.readframes(1), dtype=np.int16)
    assert int(first[0]) == int(0.25 * 32767)  # 8191: the marker, not the DSP sine
    assert int(first[1]) == int(first[0])  # dual-mono: L == R


def test_b_offline_stereo_wav_dispatches_through_the_mirror_sink(tmp_path, spy_registry) -> None:
    from pocket_tts_stream import cli

    best = cli._resolve_postproc_plan(
        pp_flags=(None, None, None, None, None),
        preset_all=True,
        channels=None,
        stereo_mode="dual",
        pp_deepfilter=True,
    )
    assert best is not None
    sine = np.sin(2.0 * np.pi * 1000.0 * np.arange(480) / 24000.0).astype(np.float32)
    cache = _make_cache({"english": _FakeModel("english", sine)})
    out = tmp_path / "out.wav"
    cli._write_wav(
        str(out),
        [],
        cache,
        None,
        50,
        parallel_source=_fake_source([[sine[:240], sine[240:]]]),
        postproc=best,
    )

    assert len(spy_registry.calls) == 1
    audio, _ = spy_registry.calls[0]
    assert audio.shape == (480,)  # the whole run, one call
    with wave.open(str(out)) as w:
        assert w.getnchannels() == 2  # the stereo mirror sink, not the mono one
        frames = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    pairs = frames[: 2 * 480].reshape(-1, 2)  # drop the finalize tail
    assert np.array_equal(pairs[:, 0], pairs[:, 1])  # dual-mono upmix of the stage output


# ---------------------------------------------------------------------------
# (b) the streaming sinks never dispatch offline stages (WAV-only by guard).
# ---------------------------------------------------------------------------


def test_c_offline_selection_never_touches_the_pcm_path(monkeypatch, spy_registry) -> None:
    from pocket_tts_stream import cli

    best = _loudness_plan()
    fast = _fast_plan()
    cache = _make_cache({"english": _FakeModel("english", np.full(24, 0.5, dtype=np.float32))})
    run = Run("audio", "en", ("state", "en"), "alba", None, "  hello  ", None)

    sink = _PcmBytes()
    monkeypatch.setattr(sys, "stdout", _FakeStdout(sink))
    cli._write_pcm([run], cache, None, 50, postproc=best)

    assert spy_registry.calls == []  # no offline dispatch on the PCM path
    best_bytes = sink.getvalue()

    sink = _PcmBytes()
    monkeypatch.setattr(sys, "stdout", _FakeStdout(sink))
    cli._write_pcm([run], cache, None, 50, postproc=fast)

    assert sink.getvalue() == best_bytes  # the offline selection adds nothing on PCM


# ---------------------------------------------------------------------------
# (c) missing optional package: warn-and-skip, output == --best-fast.
# ---------------------------------------------------------------------------


def test_d_missing_pyloudnorm_warns_and_matches_best_fast(tmp_path, monkeypatch, caplog) -> None:
    from pocket_tts_stream import cli

    monkeypatch.setitem(sys.modules, "pyloudnorm", None)  # import raises ImportError
    # Registry-isolate deepfilter too: this test's subject is the LOUDNESS
    # package's warn-and-skip mechanics, and a working deepfilter stage
    # would legitimately change the output.
    best = _loudness_plan()
    fast = _fast_plan()
    sine = np.sin(2.0 * np.pi * 1000.0 * np.arange(12000) / 24000.0).astype(np.float32)
    cache = _make_cache({"english": _FakeModel("english", sine)})
    source = _fake_source([[sine]])
    out_best = tmp_path / "best.wav"
    out_fast = tmp_path / "fast.wav"

    with caplog.at_level(30):  # WARNING
        cli._write_wav(str(out_best), [], cache, None, 50, parallel_source=source, postproc=best)
    cli._write_wav(str(out_fast), [], cache, None, 50, parallel_source=source, postproc=fast)

    assert "pyloudnorm" in caplog.text  # the warning names the missing package
    assert "loudness" in caplog.text
    assert out_best.read_bytes() == out_fast.read_bytes()  # --best degraded to --best-fast


def test_e_present_pyloudnorm_normalizes_the_wav(tmp_path, monkeypatch, caplog) -> None:
    pytest.importorskip("pyloudnorm")
    import pyloudnorm as pyln

    from pocket_tts_stream import cli

    # Registry-isolate deepfilter: same reason as test_d — the subject here
    # is the loudness stage's numeric contract, measured on the final WAV.
    best = _loudness_plan()
    fast = _fast_plan()
    sine = np.sin(2.0 * np.pi * 1000.0 * np.arange(12000) / 24000.0).astype(np.float32)
    cache = _make_cache({"english": _FakeModel("english", sine)})
    source = _fake_source([[sine]])
    out_best = tmp_path / "best.wav"
    out_fast = tmp_path / "fast.wav"

    with caplog.at_level(30):
        cli._write_wav(str(out_best), [], cache, None, 50, parallel_source=source, postproc=best)
    assert "pyloudnorm" not in caplog.text  # the extra is present: no skip warning
    cli._write_wav(str(out_fast), [], cache, None, 50, parallel_source=source, postproc=fast)

    assert out_best.read_bytes() != out_fast.read_bytes()  # the loudness stage ran

    def _spoken_left_channel(path: Path, spoken_frames: int) -> np.ndarray:
        # --best implies stereo: decode L (the dual-mono copy of the mono run)
        with wave.open(str(path)) as w:
            frames = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        return frames.reshape(-1, 2)[:spoken_frames, 0] / 32767.0

    spoken = _spoken_left_channel(out_best, 12000)  # drop the silence tail
    meter = pyln.Meter(24000)
    measured = meter.integrated_loudness(spoken)
    assert abs(measured - (-16.0)) < 1.5  # normalized to -16 LUFS (gating tolerance)
    assert float(np.max(np.abs(spoken))) <= 10.0 ** (-1.0 / 20.0) + 1e-3  # peak <= -1 dBTP


# ---------------------------------------------------------------------------
# (d) the loudness stage itself: numeric contract + unmeasurable inputs.
# ---------------------------------------------------------------------------


def test_f_loudness_run_normalizes_and_limits_length_preserving() -> None:
    pytest.importorskip("pyloudnorm")
    import pyloudnorm as pyln

    from pocket_tts_stream.postproc import loudness_run

    rng = np.random.default_rng(7)
    run = (0.05 * rng.standard_normal(24000)).astype(np.float32)  # 1 s of speech-ish noise
    out = loudness_run(run, 24000)

    assert out.shape == run.shape  # gain-only: strictly length-preserving
    meter = pyln.Meter(24000)
    measured = meter.integrated_loudness(out.astype(np.float64))
    assert abs(measured - (-16.0)) < 1.0
    assert float(np.max(np.abs(out))) <= 10.0 ** (-1.0 / 20.0) + 1e-3  # peak <= -1 dBTP


def test_g_loudness_run_returns_unmeasurable_runs_unchanged() -> None:
    pytest.importorskip("pyloudnorm")
    from pocket_tts_stream.postproc import loudness_run

    silence = np.zeros(12000, dtype=np.float32)
    assert np.array_equal(loudness_run(silence, 24000), silence)  # -inf: unchanged

    short = np.full(48, 0.5, dtype=np.float32)  # shorter than the 0.4 s gating block
    assert np.array_equal(loudness_run(short, 24000), short)  # the meter's ValueError

    with pytest.raises(ValueError, match="1-D"):
        loudness_run(np.zeros((4, 2), dtype=np.float32), 24000)
    with pytest.raises(ValueError, match="non-empty"):
        loudness_run(np.zeros(0, dtype=np.float32), 24000)


# ---------------------------------------------------------------------------
# (e) the subtitle timeline math is untouched (verification-only acceptance
# row): the fixed-input cue math is hand-checked, and the module carries no
# postproc import.
# ---------------------------------------------------------------------------


def test_h_subtitle_timeline_math_is_unchanged(tmp_path) -> None:
    runs = [
        Run("audio", "en", ("s", "en"), "alba", None, "first part", None),
        Run("pause", "en", ("s", "en"), "alba", None, "", 250),
        Run("audio", "en", ("s", "en"), "alba", None, "second part", None),
    ]
    writer = SubtitleWriter(
        kind="vtt", mode="chunk", runs=runs, language="english", voice=None, seed=None
    )
    path = tmp_path / "out.vtt"
    writer.open(path)
    # the T8 fixture's sample counts: 48 (2 ms), 6000 (250 ms pause), 72 (3 ms)
    writer.run_done(0, 48)
    writer.run_done(1, 6000)
    writer.run_done(2, 72)
    writer.finish()

    text = path.read_text(encoding="utf-8")
    assert "00:00:00.000 --> 00:00:00.002" in text  # 48 samples at 24 kHz
    assert "00:00:00.252 --> 00:00:00.255" in text  # pause advances, then the last run
    assert "00:00:00.255" in text  # the total (6120 / 24000) is unchanged

    source = (_PROJECT_ROOT / "pocket_tts_stream" / "subtitles.py").read_text(encoding="utf-8")
    assert "postproc" not in source  # subtitles never import the postproc layer


# ---------------------------------------------------------------------------
# (f) the DeepFilterNet neural stage: dep-probe isolation for its own
# optional package (independent of pyloudnorm), the stage's input validation
# (runnable WITHOUT the package — validation precedes the lazy import), and
# the package-present behavior (gated on a runtime probe — see the probe's
# docstring for the two failure modes it releases on).
# ---------------------------------------------------------------------------


def test_i_missing_deepfilter_warns_and_skips(tmp_path, monkeypatch, caplog) -> None:
    from pocket_tts_stream import cli

    monkeypatch.setitem(sys.modules, "df", None)  # import raises ImportError
    off = (None, None, None, None, None)
    plan = cli._resolve_postproc_plan(
        pp_flags=off,
        preset_all=False,
        channels=None,
        stereo_mode="dual",
        pp_deepfilter=True,
    )
    assert plan is not None and plan.offline
    sine = np.sin(2.0 * np.pi * 1000.0 * np.arange(12000) / 24000.0).astype(np.float32)
    cache = _make_cache({"english": _FakeModel("english", sine)})
    source = _fake_source([[sine]])
    out_deepfilter = tmp_path / "deepfilter.wav"
    out_plain = tmp_path / "plain.wav"

    with caplog.at_level(30):  # WARNING
        cli._write_wav(
            str(out_deepfilter), [], cache, None, 50, parallel_source=source, postproc=plan
        )
    cli._write_wav(str(out_plain), [], cache, None, 50, parallel_source=source, postproc=None)

    assert "df" in caplog.text  # the warning names the missing package
    assert "deepfilter" in caplog.text
    assert out_deepfilter.read_bytes() == out_plain.read_bytes()  # skipped: identical output


def test_j_deepfilter_run_validates_input_without_the_package() -> None:
    from pocket_tts_stream.postproc import deepfilter_run

    with pytest.raises(ValueError, match="1-D"):
        deepfilter_run(np.zeros((4, 2), dtype=np.float32), 24000)
    with pytest.raises(ValueError, match="non-empty"):
        deepfilter_run(np.zeros(0, dtype=np.float32), 24000)
    with pytest.raises(ValueError, match="24 kHz"):
        deepfilter_run(np.zeros(48, dtype=np.float32), 44100)


def _deepfilter_runtime_ready() -> bool:
    """Whether the DeepFilterNet stage actually RUNS in this env.

    The stage's real runtime path is exercised: the optional package import
    (postproc's ``torchaudio.backend`` stub unblocks deepfilternet 0.5.6's
    df.io under torchaudio>=2.9, which removed that package) AND the model
    call itself, on a tiny 0.2 s input. It releases itself when any side (a
    new deepfilternet release, a genuinely broken install) changes the
    outcome.
    """
    try:
        from pocket_tts_stream.postproc import deepfilter_run

        tiny = (0.05 * np.sin(2.0 * np.pi * 440.0 * np.arange(4800) / 24000.0)).astype(np.float32)
        out = deepfilter_run(tiny, 24000)
        assert out.shape == tiny.shape
    except Exception:  # noqa: BLE001 - any failure means the stage cannot run
        return False
    return True


_DEEPFILTER_SKIP_REASON = (
    "deepfilternet's runtime is unusable in this env (package missing, or its "
    "df.io torchaudio import fails on this env's torchaudio build); "
    "--pp-deepfilter selections warn-and-skip the stage"
)


@pytest.mark.skipif(not _deepfilter_runtime_ready(), reason=_DEEPFILTER_SKIP_REASON)
def test_k_deepfilter_run_processes_when_installed() -> None:
    from pocket_tts_stream.postproc import deepfilter_run

    rng = np.random.default_rng(11)
    run = (0.05 * rng.standard_normal(24000)).astype(np.float32)  # 1 s of speech-ish noise

    out = deepfilter_run(run, 24000)
    assert out.shape == run.shape  # DF's 480-sample @48k delay compensated by pad=True
    assert out.dtype == np.float32
    assert not np.isnan(out).any()

    # a 2 ms run (the T8-era short edge) must survive too: the model pads it
    # internally (pad=True) and the stage's trim restores the input length
    short = (0.05 * rng.standard_normal(48)).astype(np.float32)
    assert deepfilter_run(short, 24000).shape == short.shape
