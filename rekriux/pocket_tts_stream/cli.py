"""Typer CLI for the v2 streaming pipeline (T12).

Successor to ``generate_stream.py``. Reads long text (a positional argument,
or ``-`` for stdin; a file goes through ``--text-file``), resolves it into
the ordered ``Run`` list via the shared preprocessing pipeline
(``build_runs``), streams each run through its language's pocket-tts model
(``tts_run``), and writes the audio to a WAV sink.

Flag surface: the legacy set is kept (``-o/--output -v/--voice -l/--language
--sampler-decode-steps --temperature --noise-clamp --eos-threshold
--frames-after-eos --max-tokens --quantize --seed -q/--quiet --print-chunks
--dry``); ``--style --text-file --mode --max-chars --expand-contractions
--emoji-mode --no-normalize --voices-dir --pcm-out --model-idle-time
--max-models`` are added; the legacy ``-c/--chunk-size --no-copy-state
--reset-every`` flags are removed.

Postproc (all optional, default OFF): every ``--pp-*`` stage flag and the
``--best-fast`` preset are opt-in — a default
invocation passes no postproc flag at all and the chunk iterator flows
through unwrapped (byte-identical output). Each stage flag is tri-state
(``--pp-x/--no-pp-x``, ``None`` = the preset's value) so ``--best-fast
--no-pp-dcblock`` subtracts one stage from the preset; ``--channels stereo``
(+ ``--stereo-mode dual|haas``) upmixes per chunk into the stereo sinks.
Offline stages are WAV-only: ``--pp-deepfilter`` selects the DeepFilterNet
neural stage individually;
the offline selection conflicts with ``--pcm-out`` / ``--parallel`` and
refuses with exit 2. At WAV dispatch each selected stage's optional package
is probed (``OFFLINE_STAGE_DEPS``):
a missing package warns-and-skips that stage (exit 0; the output equals
the ``--best-fast`` output with only the missing stage dropped), and each
run's audio is buffered whole and dispatched through the stages before the
upmix.

Startup (R16) — a clear error BEFORE any sink is opened:
  1. scan the voice-pack index (``--voices-dir`` / ``POCKET_TTS_VOICES_DIR``);
  2. build the ``ModelCache`` (a weightless stand-in under ``--dry``);
  3. fast-fail on a missing ``--voice`` file (no model download, G8);
  4. validate the default language and pre-load its model (``--dry`` skips);
  5. build the runs — the resolver re-resolves the default voice as a cache
     hit (or re-validates it a->b->c) without re-downloading.

Guards: G11 — the WAV writer is finalized in a ``finally`` so an interrupt
never leaves a truncated header. G5 — no padding is added here (``run.text``
arrives pre-padded from ``build_runs``). D14 — the RNG is seeded exactly once,
at startup, only when ``--seed`` is given. Postproc offline guard —
``--pp-deepfilter`` (offline stages) + ``--pcm-out``/``--parallel`` exits
2 before any sink or pool exists (offline stages buffer whole runs and may
change length).

Experimental parallel mode: ``--parallel N`` (0 = off) dispatches the audio
runs to a CPU-only spawn pool via ``tts_run_parallel`` (called directly, never
routed through ``tts_run``); it is refused (exit 2) on CUDA or with
``--quantize``, and the worker count is clamped by CPU / RAM / batch size via
``parallel_budget.clamp_workers``. ``--parallel-window K`` bounds the jobs in
flight (0 = 2× workers, clamped ≥ workers). The pool is created and its
workers pre-warmed (spawn + torch import + model load, ~4.5 s/worker cold)
BEFORE ``build_runs``, so that boot overlaps run construction; the CLI's
warm ``ModelCache`` is passed on as the executor's ``head_model_cache`` (no
fresh cache build on the TTFB fast path). The pool is closed on every exit
path after creation — the executor consumes it at normal end (or on a pool
loss), and the ``finally`` here is the safety net for earlier exits; the
close is idempotent. ``--dry`` returns before any of this — the pool is
never created.
"""

from __future__ import annotations

import dataclasses
import importlib
import logging
import os
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import torch
import typer
from pocket_tts.data.audio import StreamingWAVWriter

from pocket_tts_stream import paths
from pocket_tts_stream.model_cache import ModelCache, ModelLoadError
from pocket_tts_stream.parallel_budget import clamp_workers
from pocket_tts_stream.postproc import (
    OFFLINE_STAGE_DEPS,
    OFFLINE_STAGES,
    PostprocConfig,
    PostprocState,
    process_chunk,
    upmix_dual,
    upmix_haas,
)
from pocket_tts_stream.state import Run, VoicePackIndex
from pocket_tts_stream.stereo_wav import StereoWAVWriter, stereo_pcm_bytes
from pocket_tts_stream.subtitles import SubtitleWriter
from pocket_tts_stream.tts_run import tts_run
from preprocessing import build_runs
from preprocessing.markers import (
    _PREDEFINED_VOICES,
    MarkerEvent,
    TextEvent,
    _is_source,
    _known_language,
    _lang_to_file,
    scan_markers,
)

__all__ = ["app"]

logger = logging.getLogger(__name__)

#: Mimi sink rate; ``tts_run`` yields float32 audio at this rate.
_SINK_RATE = paths.DEFAULT_SINK_RATE

_CHUNK_MODES = ("paragraph", "sentence")
_EMOJI_MODES = ("strip", "describe", "keep")
_SUBTITLE_FORMATS = ("off", "srt", "vtt", "both")
_CUE_MODES = ("chunk", "continuous")
_CHANNELS_MODES = ("mono", "stereo")
_STEREO_MODES = ("dual", "haas")

#: Hard cap on ``--parallel`` before the CPU/RAM/batch clamping (v0 safety cap).
_MAX_PARALLEL_WORKERS = 8

#: A parallel chunk source: called with the sink's ``on_run_done`` (subtitle
#: ordering) and returns the ordered audio iterator — a DIRECT ``tts_run_parallel``
#: call (the parallel path is never routed through ``tts_run``).
_ChunkSource = Callable[[Callable[[int, int], None] | None], Iterator[np.ndarray]]

app = typer.Typer(
    name="pocket-tts-stream",
    help="Stream long text through pocket-tts to a WAV file (v2 pipeline).",
    add_completion=False,
)


class _DryModel:
    """Weightless stand-in for ``--dry`` (no weights, no network).

    Satisfies the resolver's model surface (``get_state_for_audio_prompt``
    and ``flow_lm``) so a dry run resolves every voice/language to a
    placeholder state instead of downloading and loading a real model.
    ``flow_lm`` is an empty ``nn.Module`` so ``init_states`` yields ``{}``.
    """

    sample_rate: int = _SINK_RATE

    def __init__(self, language: str) -> None:
        self.language = language
        self.flow_lm = torch.nn.Module()

    def get_state_for_audio_prompt(
        self, audio_conditioning: Any, truncate: bool = False
    ) -> dict[str, Any]:
        return {"dry": True, "language": self.language, "source": audio_conditioning}


def _dry_model_factory(*args: Any, **kwargs: Any) -> _DryModel:
    """``ModelCache`` loader for ``--dry``: ignore the load kwargs, no I/O."""
    return _DryModel(str(kwargs.get("language", "")))


def _fail(message: str) -> NoReturn:
    """Print ``message`` to stderr and exit non-zero (before any sink opens)."""
    typer.echo(message, err=True)
    raise typer.Exit(code=1)


def _read_text(text: str | None, text_file: Path | None) -> str:
    """Read the input: ``--text-file``, else the positional (or ``-``=stdin).

    The positional argument is always literal text, never a path — file
    input goes through ``--text-file``. (The legacy "text or path" probe
    was a footgun: strings over 255 bytes raised ENAMETOOLONG from the
    existence check, and text matching a local filename was re-read as a
    file.)
    """
    if text_file is not None:
        return text_file.read_text(encoding="utf-8")
    if text is None or text == "-":
        return sys.stdin.read()
    return text


def _print_runs(runs: list[Run]) -> None:
    """Print each run as ``(language, voice_id, style, text)`` (or its pause)."""
    for run in runs:
        if run.kind == "pause":
            typer.echo(f"pause: {run.ms}ms")
        else:
            typer.echo(f"run: ({run.language!r}, {run.voice_id!r}, {run.style!r}, {run.text!r})")


def _validate_default_voice(voice: str | None, language: str, index: VoicePackIndex) -> str | None:
    """R16: validate the default ``--voice`` via the same a->b->c the runtime
    markers use (voice-pack index, then a predefined name / URL / file path).

    Returns a clear error message when the voice is unusable, else ``None``.
    A missing local file is a fast-fail (G8) detected BEFORE any model load;
    a URL (``hf://`` / ``http(s)://``) is never existence-checked (the model
    downloads it).
    """
    if voice is None:
        return None
    file_lang = _lang_to_file(language)
    if index.get(voice, file_lang) is not None:
        return None
    if voice in _PREDEFINED_VOICES:
        return None
    if _is_source(voice):
        if voice.startswith(("http://", "https://", "hf://")):
            return None
        if not Path(voice).expanduser().exists():
            return f"voice file {voice!r} does not exist"
        return None
    return (
        f"unknown voice {voice!r} for language {language!r} "
        "(expected a voice-pack id, a predefined voice, or an audio file path)"
    )


_warned_stale_default_voice = False


def _warn_stale_default_voice(voice: str | None) -> None:
    """Advisory warn-once: a default ``--voice`` that is the model's built-in
    state (``None``) or a predefined pocket-tts name uses an embedding that
    pocket-tts 3.0.2 pins to an upstream commit (``@e81d79e``) and can be
    stale vs the current weights (symptom: quiet / early-EOS audio, e.g.
    English -> alba). A local audio file, a voice-pack id, or an
    ``hf://``/URL voice computes a fresh embedding and never warns. Advisory
    only — never raises, never blocks; at most once per process (the house
    warn-once pattern shared with ``preprocessing/pause.py``).
    """
    global _warned_stale_default_voice
    if _warned_stale_default_voice:
        return
    if voice is None or voice in _PREDEFINED_VOICES:
        _warned_stale_default_voice = True
        if voice is None:
            logger.warning(
                "no --voice given: the model's built-in voice is a predefined "
                "pocket-tts voice whose embedding is commit-pinned by "
                "pocket-tts 3.0.2 (@e81d79e) and can be stale vs the current "
                "weights (symptom: quiet / early-EOS audio, e.g. English -> "
                "alba). Pass an explicit --voice with a local audio file "
                "(wav/mp3/ogg/flac) or an hf:// URL to compute a fresh "
                "embedding."
            )
        else:
            logger.warning(
                "default voice %r is a predefined pocket-tts voice whose "
                "embedding is commit-pinned by pocket-tts 3.0.2 (@e81d79e) "
                "and can be stale vs the current weights (symptom: quiet / "
                "early-EOS audio, e.g. English -> alba). Pass an explicit "
                "--voice with a local audio file (wav/mp3/ogg/flac) or an "
                "hf:// URL to compute a fresh embedding.",
                voice,
            )


def _cache_kwargs(
    temperature: float | None,
    sampler_decode_steps: int | None,
    noise_clamp: float | None,
    eos_threshold: float | None,
    quantize: bool,
) -> dict[str, Any]:
    """The ``ModelCache`` kwargs shared by the sequential and parallel paths.

    D9: the parallel executor rebuilds every cache from these kwargs, so the
    generation flags (``temp``, ``sampler_decode_steps``, ``noise_clamp``,
    ``eos_threshold``, ``quantize``) ride through to the workers — never
    silently dropped.
    """
    kwargs: dict[str, Any] = {"quantize": quantize}
    if temperature is not None:
        kwargs["temp"] = temperature
    if sampler_decode_steps is not None:
        kwargs["sampler_decode_steps"] = sampler_decode_steps
    if noise_clamp is not None:
        kwargs["noise_clamp"] = noise_clamp
    if eos_threshold is not None:
        kwargs["eos_threshold"] = eos_threshold
    return kwargs


def _build_real_model_cache(
    max_models: int,
    model_idle_time: float,
    temperature: float | None,
    sampler_decode_steps: int | None,
    noise_clamp: float | None,
    eos_threshold: float | None,
    quantize: bool,
) -> ModelCache:
    """The real (weight-loading) ``ModelCache``; unset knobs use the defaults."""
    return ModelCache(
        max_models=max_models,
        idle_time=model_idle_time,
        **_cache_kwargs(temperature, sampler_decode_steps, noise_clamp, eos_threshold, quantize),
    )


def _prewarm_languages(raw: str, default_language: str) -> list[str]:
    """Languages to pre-warm in the pool workers, computed BEFORE build_runs.

    A cheap superset of what the batch's pool jobs will need: the default
    language plus every ``<|lang:...|>`` marker value that is a known language
    (unknown values are logged-and-kept by the resolver, so they can never
    become a run language). ``ModelCache`` resolves short codes and full names
    to the same entry, so the set cannot double-load a model. A language the
    scan misses would simply be loaded on demand in its worker at dispatch
    time — slightly slower, still correct. The superset may also pre-warm a
    language only the head run uses (the head synthesizes in the parent from
    the CLI's warm cache): one extra per-worker load in that shape, never a
    correctness issue.
    """
    languages = [default_language]
    for event in scan_markers(raw):
        if not isinstance(event, MarkerEvent) or event.tag != "lang" or not event.value:
            continue
        code = _known_language(event.value)
        if code is not None and code not in languages:
            languages.append(code)
    return languages


def _estimate_audio_runs(raw: str, max_chars: int) -> int:
    """Lower-bound estimate of the audio-run count, computed BEFORE build_runs.

    The exact count is only known once the chunker ran (it needs the resolved
    voice states), but the pool must be sized first so worker boot overlaps
    run construction. Two cheap lower bounds over the raw text, floored at 2:

    - length: an audio run's text is at most ``max_chars`` characters, so the
      batch needs at least ceil(text length / max_chars) audio runs;
    - paragraphs: every non-empty double-newline segment yields at least one
      audio run in both chunk modes.

    An overestimate is harmless — workers spawn lazily on submit, so unused
    pool capacity never materializes — while an underestimate would clamp the
    pool below its useful size, hence the floor. (Sentence-mode texts with
    many short sentences can still under-count slightly: bounded, and it errs
    conservative rather than silent.)
    """
    events = scan_markers(raw)
    text = "".join(event.text for event in events if isinstance(event, TextEvent))
    by_length = -(-len(text) // max_chars)
    paragraphs = sum(1 for part in raw.split("\n\n") if part.strip())
    return max(2, by_length, paragraphs)


def _write_wav(
    output: str,
    runs: list[Run],
    model_cache: ModelCache,
    frames_after_eos: int | None,
    max_tokens: int,
    *,
    subtitle_writers: Sequence[SubtitleWriter] | None = None,
    parallel_source: _ChunkSource | None = None,
    postproc: _PostprocPlan | None = None,
) -> int:
    """G11: stream the runs to a WAV file, finalizing the sink on every path.

    An interrupt (Ctrl-C) or a mid-stream model-load failure finalizes the
    header (so the file is never left truncated) before exiting non-zero.
    The optional subtitle writers are finalized in the same ``finally``:
    ``finish()`` is idempotent, so an interrupted run still leaves a valid
    caption file. ``parallel_source`` (experimental) replaces the sequential
    ``tts_run`` call with a direct ``tts_run_parallel`` call; when ``None``
    the sequential path is byte-identical to the pre-parallel behavior.
    A ``postproc`` plan routes to the stereo mirror sink or wraps the chunk
    iterator with the DSP chain; ``None`` (the default invocation) touches
    nothing on the pre-postproc path. When the plan selects the offline
    stages, each registered stage's package is probed first (warn-and-skip
    on a missing one) and the runnable names ride into the per-run
    buffering wrapper — WAV mode only (the ``generate`` exit-2 guard keeps
    them off the streaming sinks).
    """
    offline_stages: tuple[tuple[str, dict[str, Any]], ...] = ()
    if postproc is not None and postproc.offline:
        offline_stages = _resolve_offline_stages(postproc.offline_selection)
    on_run_done: Callable[[int, int], None] | None = None
    if subtitle_writers is not None:

        def _notify_subtitles(index: int, samples: int) -> None:
            for sub in subtitle_writers:
                sub.run_done(index, samples)

        on_run_done = _notify_subtitles
    if postproc is not None and postproc.stereo:
        return _write_wav_stereo(
            output,
            runs,
            model_cache,
            frames_after_eos,
            max_tokens,
            postproc,
            subtitle_writers=subtitle_writers,
            parallel_source=parallel_source,
            offline_stages=offline_stages,
        )
    total = 0
    with open(output, "wb") as out:
        writer = StreamingWAVWriter(out, _SINK_RATE)
        writer.write_header(_SINK_RATE)
        try:
            if postproc is not None:
                chunks = _postproc_chunks(
                    _run_source(
                        runs,
                        model_cache,
                        frames_after_eos,
                        max_tokens,
                        parallel_source=parallel_source,
                    ),
                    on_run_done,
                    postproc,
                    offline_stages=offline_stages,
                )
            elif parallel_source is not None:
                chunks = parallel_source(on_run_done)
            else:
                chunks = tts_run(
                    runs,
                    model_cache,
                    frames_after_eos=frames_after_eos,
                    max_tokens=max_tokens,
                    on_run_done=on_run_done,
                )
            for chunk in chunks:
                writer.write_pcm_data(torch.from_numpy(chunk))
                total += chunk.size
        except ModelLoadError as exc:
            typer.echo(f"error: generation aborted: {exc.reason}", err=True)
            raise typer.Exit(code=1)
        except KeyboardInterrupt:
            logger.warning("interrupted; partial audio written to %s", output)
            raise typer.Exit(code=1)
        finally:
            for sub in subtitle_writers or ():
                sub.finish()
            writer.finalize()
    logger.info("written to %s", output)
    return total


def _write_wav_stereo(
    output: str,
    runs: list[Run],
    model_cache: ModelCache,
    frames_after_eos: int | None,
    max_tokens: int,
    plan: _PostprocPlan,
    *,
    subtitle_writers: Sequence[SubtitleWriter] | None = None,
    parallel_source: _ChunkSource | None = None,
    offline_stages: tuple[tuple[str, dict[str, Any]], ...] = (),
) -> int:
    """G11 stereo mirror of ``_write_wav``: per-chunk ``(N, 2)`` pairs through
    ``StereoWAVWriter`` (T2's channels=2 mirror of the vendored mono sink —
    same first-chunk buffering and 200 ms finalize tail). The postproc chain
    and upmix run per chunk before the sink; with ``offline_stages`` the
    whole run is buffered and dispatched through them before the upmix
    (one upmixed chunk per run). Subtitles stay a pure side
    channel (sample counts are per-run mono counts, unaffected by the
    upmix). Sink + error handling mirror the mono block verbatim; the sink
    types differ, so the sinks stay separate (the T2 mirror convention).
    """
    on_run_done: Callable[[int, int], None] | None = None
    if subtitle_writers is not None:

        def _notify_subtitles(index: int, samples: int) -> None:
            for sub in subtitle_writers:
                sub.run_done(index, samples)

        on_run_done = _notify_subtitles
    total = 0
    with open(output, "wb") as out:
        writer = StereoWAVWriter(out, _SINK_RATE)
        writer.write_header(_SINK_RATE)
        try:
            chunks = _postproc_chunks(
                _run_source(
                    runs, model_cache, frames_after_eos, max_tokens, parallel_source=parallel_source
                ),
                on_run_done,
                plan,
                offline_stages=offline_stages,
            )
            for pairs in chunks:
                writer.write_pcm_data(pairs)
                total += pairs.shape[0] if pairs.ndim == 2 else pairs.size
        except ModelLoadError as exc:
            typer.echo(f"error: generation aborted: {exc.reason}", err=True)
            raise typer.Exit(code=1)
        except KeyboardInterrupt:
            logger.warning("interrupted; partial audio written to %s", output)
            raise typer.Exit(code=1)
        finally:
            for sub in subtitle_writers or ():
                sub.finish()
            writer.finalize()
    logger.info("written to %s", output)
    return total


def _write_pcm(
    runs: list[Run],
    model_cache: ModelCache,
    frames_after_eos: int | None,
    max_tokens: int,
    *,
    parallel_source: _ChunkSource | None = None,
    postproc: _PostprocPlan | None = None,
) -> int:
    """G11: stream the runs as 16-bit PCM (mono, 24 kHz) to stdout for live use.

    ``tts_run`` yields 1-D float32 samples in [-1, 1]; each chunk is clipped and
    scaled to int16 (2 bytes per sample, so every write is a whole number of
    samples — never a partial frame) and written to the binary stdout for a
    piped consumer (pipecat, a device, ``aplay``, ...). A consumer that closes
    the pipe early raises ``BrokenPipeError``: stdout's fd is then redirected
    to devnull (silencing the interpreter's final flush, which would otherwise
    raise a second ``BrokenPipeError``) and we exit cleanly with code 0 — never
    a raw traceback (G11). ``parallel_source`` (experimental) replaces the
    sequential ``tts_run`` call with a direct ``tts_run_parallel`` call. A
    ``postproc`` plan wraps the chunk iterator with the DSP chain, and stereo
    routes to ``_write_pcm_stereo`` (the DSP chain is mono by contract, so it
    runs before the upmix); ``None`` keeps the mono path untouched.
    """
    if postproc is not None and postproc.stereo:
        return _write_pcm_stereo(
            _postproc_chunks(
                _run_source(
                    runs, model_cache, frames_after_eos, max_tokens, parallel_source=parallel_source
                ),
                None,
                postproc,
            )
        )
    total = 0
    out = sys.stdout.buffer
    try:
        if postproc is not None:
            chunks = _postproc_chunks(
                _run_source(
                    runs, model_cache, frames_after_eos, max_tokens, parallel_source=parallel_source
                ),
                None,
                postproc,
            )
        elif parallel_source is not None:
            chunks = parallel_source(None)
        else:
            chunks = tts_run(
                runs, model_cache, frames_after_eos=frames_after_eos, max_tokens=max_tokens
            )
        for chunk in chunks:
            samples = chunk if isinstance(chunk, np.ndarray) else np.asarray(chunk)
            pcm = np.clip(samples, -1.0, 1.0)
            out.write((pcm * 32767.0).astype(np.int16).tobytes())
            total += samples.size
        out.flush()
        return total
    except BrokenPipeError:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, out.fileno())
        raise typer.Exit(code=0)
    except ModelLoadError as exc:
        typer.echo(f"error: generation aborted: {exc.reason}", err=True)
        raise typer.Exit(code=1)
    except KeyboardInterrupt:
        logger.warning("interrupted; partial PCM written to stdout")
        raise typer.Exit(code=1)


def _write_pcm_stereo(chunks: Iterable[np.ndarray]) -> int:
    """G11: stream pre-upmixed stereo chunks as interleaved int16 L/R to stdout.

    Stereo ``--pcm-out`` write half (routed by ``--channels stereo``):
    each chunk is an ``(N, 2)`` float L/R pair array — the shape
    ``postproc.upmix_dual`` / ``upmix_haas`` yield — converted exactly like
    the mono sink (clip to [-1, 1], *32767, int16) and interleaved, so the
    byte count is 4 x the mono sample count. Error handling mirrors
    ``_write_pcm``: a broken pipe is a clean exit 0 via the devnull
    redirect (G11); abort/interrupt paths are identical.
    """
    total = 0
    out = sys.stdout.buffer
    try:
        for pairs in chunks:
            out.write(stereo_pcm_bytes(pairs))
            total += pairs.shape[0] if pairs.ndim == 2 else pairs.size
        out.flush()
        return total
    except BrokenPipeError:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, out.fileno())
        raise typer.Exit(code=0)
    except ModelLoadError as exc:
        typer.echo(f"error: generation aborted: {exc.reason}", err=True)
        raise typer.Exit(code=1)
    except KeyboardInterrupt:
        logger.warning("interrupted; partial PCM written to stdout")
        raise typer.Exit(code=1)


#: The five per-stage tri-state flags, in ``PostprocConfig`` field order.
_PP_STAGE_FIELDS = ("dcblock", "hpf", "level", "clip", "limit")


@dataclasses.dataclass(frozen=True, slots=True)
class _PostprocPlan:
    """The resolved postproc routing for one CLI invocation (todo 3).

    ``config`` is the DSP chain, ``None`` when every stage is off; ``stereo``
    routes chunks through the stereo upmix into the stereo sinks; ``haas``
    picks ``upmix_haas`` (dual-mono when False); ``offline`` records that the
    offline (WAV-only) stages were selected — by the individual
    ``--pp-deepfilter`` flag — for
    the exit-2 guard; ``offline_selection`` is the requested
    ``(stage name, kwargs)`` pairs the WAV dispatch dep-probes and runs.
    """

    config: PostprocConfig | None
    stereo: bool = False
    haas: bool = False
    offline: bool = False
    offline_selection: tuple[tuple[str, dict[str, Any]], ...] = ()


def _resolve_postproc_plan(
    *,
    pp_flags: tuple[bool | None, ...],
    preset_all: bool,
    channels: str | None,
    stereo_mode: str,
    pp_deepfilter: bool = False,
) -> _PostprocPlan | None:
    """Merge the per-stage tri-state flags over the preset base into a plan.

    Each ``--pp-*`` DSP flag is tri-state: ``True``/``False`` set the stage
    explicitly (so ``--best-fast --no-pp-dcblock`` subtracts one stage),
    ``None`` keeps the base — all-off without a preset (the byte-identical
    default), all-on with ``--best-fast``.
    ``channels`` unset follows the preset too (stereo) and stays mono
    otherwise. The offline selection is the individual ``--pp-deepfilter``
    flag: it selects the neural stage. Postproc is fully disabled — no plan,
    no state,
    no wrapper — when no DSP stage is on and the output is mono; an offline
    selection keeps the plan alive even then (an offline-only mono run is
    legal).
    """
    stages = tuple(f if f is not None else preset_all for f in pp_flags)
    config: PostprocConfig | None = (
        PostprocConfig(
            dcblock=stages[0], hpf=stages[1], level=stages[2], clip=stages[3], limit=stages[4]
        )
        if any(stages)
        else None
    )
    resolved_channels = channels if channels is not None else ("stereo" if preset_all else "mono")
    stereo = resolved_channels == "stereo"
    selection: dict[str, dict[str, Any]] = {}
    if pp_deepfilter:
        selection["deepfilter"] = {}
    offline_selection = tuple(
        (name, selection[name]) for name in OFFLINE_STAGES if name in selection
    )
    offline = bool(offline_selection)
    if config is None and not stereo and not offline:
        return None
    return _PostprocPlan(
        config=config,
        stereo=stereo,
        haas=stereo_mode == "haas",
        offline=offline,
        offline_selection=offline_selection,
    )


def _resolve_offline_stages(
    selection: tuple[tuple[str, dict[str, Any]], ...],
) -> tuple[tuple[str, dict[str, Any]], ...]:
    """The requested offline stages that are runnable right now.

    Each requested ``(name, kwargs)`` pair whose package
    (``OFFLINE_STAGE_DEPS``) fails to import is warned about ONCE here —
    naming the package — and skipped, so a selection containing an
    uninstalled stage completes with the remaining ones (a ``--best`` run
    without an optional extra equals the same run with only the missing
    stage dropped). The probe is a real import (the exact call the stage
    itself performs), so availability here guarantees the stage's own
    import at flush time.
    """
    runnable: list[tuple[str, dict[str, Any]]] = []
    for name, kwargs in selection:
        package = OFFLINE_STAGE_DEPS.get(name)
        if package is not None:
            try:
                importlib.import_module(package)
            except ImportError:
                logger.warning(
                    "offline postproc stage %r skipped: the optional package %r could "
                    "not be imported (missing or a broken install; install the "
                    "postproc extra: uv sync --extra postproc)",
                    name,
                    package,
                )
                continue
        runnable.append((name, kwargs))
    return tuple(runnable)


def _apply_postproc(
    chunks: Iterator[np.ndarray], plan: _PostprocPlan, state: PostprocState | None
) -> Iterator[np.ndarray]:
    """Yield plan-processed chunks: the DSP chain per chunk, then the upmix.

    ``state`` carries the whole stream and is reset at run boundaries by the
    chained ``on_run_done`` (chunk content alone cannot delimit adjacent
    runs); the upmix is stateless and applied last (postproc is mono by
    contract — never upmix an already-paired chunk).
    """
    for chunk in chunks:
        if chunk.size == 0:
            # Zero-length executor edge (e.g. a 0-ms pause): it contributes
            # no bytes to any sink, and the DSP/upmix stages reject empty
            # chunks — skip it.
            continue
        processed = process_chunk(chunk, state) if state is not None else chunk
        if plan.stereo:
            yield upmix_haas(processed) if plan.haas else upmix_dual(processed)
        else:
            yield processed


def _postproc_chunks(
    base: _ChunkSource,
    on_run_done: Callable[[int, int], None] | None,
    plan: _PostprocPlan,
    offline_stages: tuple[tuple[str, dict[str, Any]], ...] = (),
) -> Iterator[np.ndarray]:
    """Wrap a chunk source with the postproc chain (todos 3/4 wiring).

    Builds the per-run ``PostprocState`` and chains a reset into the source's
    ``on_run_done``: both executors fire that callback after a run's chunks
    are delivered and before the next run's first chunk is pulled, so every
    run starts from fresh filter memory and unity gains while the caller's
    own callback (subtitles) still fires first.

    With ``offline_stages`` (WAV mode only), the DSP-processed mono chunks of
    each run are buffered whole and dispatched through the offline stages at
    the run boundary. The boundary callback itself only RAISES A FLAG — the
    executors wrap ``on_run_done`` in a log-not-raise guard, so real stage
    work happens in the wrapper generator (the moment it observes the flag)
    or a stage failure would be swallowed as a log line and the run silently
    dropped. The last run's callback fires inside the pull that ends the
    stream, so the flush also runs on exhaustion. The stages' combined
    output replaces the run's chunks wholesale (the seam allows length
    changes); the upmix applies to it last, exactly as for streamed chunks.
    """
    state = PostprocState(config=plan.config) if plan.config is not None else None
    if not offline_stages:
        return _streamed_postproc_chunks(base, on_run_done, plan, state)
    buffer: list[np.ndarray] = []
    boundary_seen = False

    def _chained(index: int, samples: int) -> None:
        nonlocal boundary_seen
        if on_run_done is not None:
            on_run_done(index, samples)
        if state is not None:
            state.reset()
        boundary_seen = True

    def _flush() -> np.ndarray | None:
        """Offline-process the buffered run; ``None`` = contributes no bytes."""
        if not buffer:
            return None
        run_audio = np.concatenate(buffer)
        buffer.clear()
        for name, kwargs in offline_stages:
            run_audio = OFFLINE_STAGES[name](run_audio, _SINK_RATE, **kwargs)
        run_audio = np.asarray(run_audio, dtype=np.float32)
        if run_audio.size == 0:
            return None
        if plan.stereo:
            return upmix_haas(run_audio) if plan.haas else upmix_dual(run_audio)
        return run_audio

    def _offline_stream() -> Iterator[np.ndarray]:
        nonlocal boundary_seen
        for chunk in base(_chained):
            if boundary_seen:
                boundary_seen = False
                out = _flush()
                if out is not None:
                    yield out
            if chunk.size == 0:
                # Zero-length executor edge (e.g. a 0-ms pause): contributes
                # no bytes to any sink — same skip as the streamed path.
                continue
            buffer.append(process_chunk(chunk, state) if state is not None else chunk)
        if boundary_seen:
            out = _flush()
            if out is not None:
                yield out

    return _offline_stream()


def _streamed_postproc_chunks(
    base: _ChunkSource,
    on_run_done: Callable[[int, int], None] | None,
    plan: _PostprocPlan,
    state: PostprocState | None,
) -> Iterator[np.ndarray]:
    """The T3 streaming wrapper, verbatim: DSP per chunk, upmix last."""

    def _chained(index: int, samples: int) -> None:
        if on_run_done is not None:
            on_run_done(index, samples)
        if state is not None:
            state.reset()

    resolved: Callable[[int, int], None] | None = _chained if state is not None else on_run_done
    return _apply_postproc(base(resolved), plan, state)


def _run_source(
    runs: list[Run],
    model_cache: ModelCache,
    frames_after_eos: int | None,
    max_tokens: int,
    *,
    parallel_source: _ChunkSource | None = None,
) -> _ChunkSource:
    """The batch's base chunk source: the parallel source when given, else a
    sequential ``tts_run`` closure — the one dispatch point both sinks and the
    postproc wrapper share."""
    if parallel_source is not None:
        return parallel_source

    def _sequential(on_run_done: Callable[[int, int], None] | None) -> Iterator[np.ndarray]:
        return tts_run(
            runs,
            model_cache,
            frames_after_eos=frames_after_eos,
            max_tokens=max_tokens,
            on_run_done=on_run_done,
        )

    return _sequential


@app.command()
def generate(
    text: str = typer.Argument(
        "-", help="Input text, or '-' to read from stdin (use --text-file for a file)."
    ),
    output: str = typer.Option("output.wav", "-o", "--output", help="Output WAV path."),
    voice: str | None = typer.Option(
        None,
        "-v",
        "--voice",
        help="Default voice: a predefined name, a voice-pack id, or an audio file "
        "path / hf:// URL.",
    ),
    style: str | None = typer.Option(
        None, "--style", help="Default style (resets to the voice's base at each newline)."
    ),
    language: str = typer.Option("french_24l", "-l", "--language", help="Default language model."),
    text_file: Path | None = typer.Option(
        None,
        "--text-file",
        help="Read the input text from this file instead of the positional argument.",
    ),
    mode: str = typer.Option(
        "paragraph", "--mode", help=f"Chunking mode ({', '.join(_CHUNK_MODES)})."
    ),
    max_chars: int = typer.Option(120, "--max-chars", help="Max characters per chunk (>= 1)."),
    expand_contractions: bool = typer.Option(
        False, "--expand-contractions", help="Expand contractions in text runs."
    ),
    emoji_mode: str = typer.Option(
        "describe", "--emoji-mode", help=f"Emoji policy ({', '.join(_EMOJI_MODES)})."
    ),
    no_normalize: bool = typer.Option(False, "--no-normalize", help="Skip text normalization."),
    no_ellipsis_pause: bool = typer.Option(
        False,
        "--no-ellipsis-pause",
        help="Keep ellipses literal; do not map ... / … to <|pause|> (on by default).",
    ),
    voices_dir: str | None = typer.Option(
        None, "--voices-dir", help="Voice-pack root (default: $POCKET_TTS_VOICES_DIR or ./voices)."
    ),
    sampler_decode_steps: int | None = typer.Option(
        None, "--sampler-decode-steps", help="LSD sampler decode steps (more = higher quality)."
    ),
    temperature: float | None = typer.Option(None, "--temperature", help="Sampling temperature."),
    noise_clamp: float | None = typer.Option(None, "--noise-clamp", help="Noise clamp."),
    eos_threshold: float | None = typer.Option(None, "--eos-threshold", help="EOS threshold."),
    frames_after_eos: int | None = typer.Option(
        None,
        "--frames-after-eos",
        help="Frames to generate after EOS (default: the model decides).",
    ),
    max_tokens: int = typer.Option(
        50, "--max-tokens", help="Max latent tokens generated per chunk."
    ),
    quantize: bool = typer.Option(False, "--quantize", help="Apply int8 quantization."),
    seed: int | None = typer.Option(None, "--seed", help="Random seed (reproducible generation)."),
    model_idle_time: float = typer.Option(
        300.0, "--model-idle-time", help="Evict a language's model after this many seconds idle."
    ),
    max_models: int = typer.Option(4, "--max-models", help="Max languages kept loaded at once."),
    subtitles: str = typer.Option(
        "off",
        "--subtitles",
        help="Also write subtitle files: off, srt, vtt, or both (WAV mode only).",
    ),
    subtitle_cues: str = typer.Option(
        "chunk",
        "--subtitle-cues",
        help="Subtitle cue granularity: chunk (one cue per audio run, id = run index) "
        "or continuous (one cue spanning all audio).",
    ),
    quiet: bool = typer.Option(False, "-q", "--quiet", help="Suppress INFO logging."),
    print_chunks: bool = typer.Option(
        False, "--print-chunks", help="Print the resolved runs before generating."
    ),
    dry: bool = typer.Option(
        False, "--dry", help="Print the resolved runs only; skip model load and audio generation."
    ),
    pcm_out: bool = typer.Option(
        False, "--pcm-out", help="Write 16-bit PCM (mono, 24 kHz) to stdout instead of a WAV file."
    ),
    parallel: int = typer.Option(
        0,
        "--parallel",
        help="EXPERIMENTAL: synthesize audio runs in a CPU-only spawn pool (0 = off; "
        "clamped to 8, then by CPU/RAM/batch size; refused on CUDA or with --quantize).",
    ),
    parallel_window: int = typer.Option(
        0,
        "--parallel-window",
        help="EXPERIMENTAL: max jobs in flight in parallel mode (0 = 2x workers; "
        "clamped >= workers). Requires --parallel.",
    ),
    pp_dcblock: bool | None = typer.Option(
        None,
        "--pp-dcblock/--no-pp-dcblock",
        help="Postproc DC-blocker stage; unset keeps the preset's value "
        "(off unless a --pp-* flag or preset enables postproc).",
    ),
    pp_hpf: bool | None = typer.Option(
        None,
        "--pp-hpf/--no-pp-hpf",
        help="Postproc 60-80 Hz high-pass stage; unset keeps the preset's value.",
    ),
    pp_level: bool | None = typer.Option(
        None,
        "--pp-level/--no-pp-level",
        help="Postproc slew-limited RMS leveling stage; unset keeps the preset's value.",
    ),
    pp_clip: bool | None = typer.Option(
        None,
        "--pp-clip/--no-pp-clip",
        help="Postproc tanh soft-clip stage; unset keeps the preset's value.",
    ),
    pp_limit: bool | None = typer.Option(
        None,
        "--pp-limit/--no-pp-limit",
        help="Postproc peak-limiter stage; unset keeps the preset's value.",
    ),
    pp_deepfilter: bool = typer.Option(
        False,
        "--pp-deepfilter",
        help="Neural offline stage: DeepFilterNet denoise per run "
        "(WAV-only; needs the deepfilternet package, else warned and skipped).",
    ),
    channels: str | None = typer.Option(
        None,
        "--channels",
        help="Output channels: mono (default) or stereo 2ch L/R "
        "(stereo is also implied by --best-fast).",
    ),
    stereo_mode: str = typer.Option(
        "dual", "--stereo-mode", help="Stereo upmix: dual (dual-mono) or haas (widened right)."
    ),
    best_fast: bool = typer.Option(
        False, "--best-fast", help="Fast preset: every DSP stage + stereo, no offline stages."
    ),
) -> None:
    logging.basicConfig(
        level=logging.ERROR if quiet else logging.INFO, format="%(levelname)s %(message)s"
    )

    if mode not in _CHUNK_MODES:
        _fail(f"--mode must be one of {', '.join(_CHUNK_MODES)} (got {mode!r})")
    if emoji_mode not in _EMOJI_MODES:
        _fail(f"--emoji-mode must be one of {', '.join(_EMOJI_MODES)} (got {emoji_mode!r})")
    if subtitles not in _SUBTITLE_FORMATS:
        _fail(f"--subtitles must be one of {', '.join(_SUBTITLE_FORMATS)} (got {subtitles!r})")
    if subtitle_cues not in _CUE_MODES:
        _fail(f"--subtitle-cues must be one of {', '.join(_CUE_MODES)} (got {subtitle_cues!r})")
    if max_chars < 1:
        _fail("--max-chars must be >= 1")
    if parallel < 0:
        _fail("--parallel must be >= 0")
    if parallel_window < 0:
        _fail("--parallel-window must be >= 0")
    if channels is not None and channels not in _CHANNELS_MODES:
        _fail(f"--channels must be one of {', '.join(_CHANNELS_MODES)} (got {channels!r})")
    if stereo_mode not in _STEREO_MODES:
        _fail(f"--stereo-mode must be one of {', '.join(_STEREO_MODES)} (got {stereo_mode!r})")

    # Postproc routing (todo 3): resolve the per-stage flags over the preset
    # base ONCE, before any sink or pool exists.
    plan = _resolve_postproc_plan(
        pp_flags=(pp_dcblock, pp_hpf, pp_level, pp_clip, pp_limit),
        preset_all=best_fast,
        channels=channels,
        stereo_mode=stereo_mode,
        pp_deepfilter=pp_deepfilter,
    )
    if stereo_mode == "haas" and (plan is None or not plan.stereo):
        logger.warning("--stereo-mode haas ignored without --channels stereo")

    # D3 guards — before ANY model load or pool creation: the experimental
    # parallel executor is CPU-only and cannot carry --quantize (torchao +
    # spawn). Hard-refuse with exit code 2; never clamp to W=1 instead.
    if parallel > 0:
        if torch.cuda.is_available():
            typer.echo("parallel mode is CPU-only", err=True)
            raise typer.Exit(code=2)
        if quantize:
            typer.echo("parallel+quantize not supported in v0", err=True)
            raise typer.Exit(code=2)

    # Postproc offline guard (todos 3/5): the offline stages buffer a whole
    # run and may change its length, so they need the WAV sink — raw
    # streaming (--pcm-out) and the parallel pool (no per-run buffering hook
    # in the parent) can never host them. Checked against the offline
    # selection intent (the individual --pp-deepfilter flag); mirrors the D3
    # exit-2 pattern above, before any sink opens.
    if plan is not None and plan.offline and (pcm_out or parallel > 0):
        typer.echo(
            "--pp-deepfilter enables offline postproc stages that are "
            "WAV-only; they conflict with --pcm-out and --parallel",
            err=True,
        )
        raise typer.Exit(code=2)

    # D14: seed the RNG exactly once, at startup, only when requested.
    if seed is not None:
        torch.manual_seed(seed)
        logger.info("RNG seed set to %d", seed)

    # R16(1): voice-pack index (POCKET_TTS_VOICES_DIR when the flag is unset).
    index = VoicePackIndex(Path(voices_dir) if voices_dir is not None else paths.VOICES_ROOT)
    index.scan()

    try:
        raw = _read_text(text, text_file)
    except OSError as exc:
        _fail(f"could not read input: {exc}")
    if not raw.strip():
        typer.echo("no text to synthesize (empty input)", err=True)
        return

    normalized_language = language.strip().lower()

    # Advisory (warn-once): a built-in / predefined default voice may use a
    # stale, commit-pinned embedding on pocket-tts 3.0.2. Placed before the
    # --dry return so the warning is observable in a dry run (no model).
    _warn_stale_default_voice(voice)

    # R16(2): the model cache (a weightless stand-in under --dry).
    if dry:
        model_cache = ModelCache(
            max_models=max_models, idle_time=model_idle_time, loader=_dry_model_factory
        )
    else:
        model_cache = _build_real_model_cache(
            max_models,
            model_idle_time,
            temperature,
            sampler_decode_steps,
            noise_clamp,
            eos_threshold,
            quantize,
        )

    # Experimental parallel mode (D6 wall/TTFB fix): create + pre-warm the
    # spawn pool BEFORE the serial startup work it can hide — the R16(4)
    # default-model preload AND build_runs. Worker boot (spawn + torch
    # import + model pre-warm, ~4.5 s/worker cold) then overlaps both
    # instead of sitting inside the timed synthesis window.
    # ProcessPoolExecutor spawns processes lazily on first submit, so the
    # pool is force-booted with one trivial submit per worker; the real
    # dispatch later FIFOs behind those (already-completed) warmups. The
    # executor module import also pins OMP/MKL/OPENBLAS_NUM_THREADS=1 in
    # os.environ — imported here, strictly before the pool exists.
    pool: ProcessPoolExecutor | None = None
    workers = 0
    window = 0
    cache_kwargs: dict[str, Any] = {}
    pool_started_at = 0.0
    if parallel > 0 and not dry:
        requested = parallel
        if requested > _MAX_PARALLEL_WORKERS:
            logger.info("--parallel %d clamped to %d", requested, _MAX_PARALLEL_WORKERS)
            requested = _MAX_PARALLEL_WORKERS
        preload_languages = _prewarm_languages(raw, normalized_language)
        # The audio-run count is only exact after build_runs; size the pool
        # from a conservative lower bound instead. tts_run_parallel gets this
        # SAME clamped value as its ``workers``; if build_runs then reveals
        # fewer audio runs than workers, the extras simply never spawn.
        workers = clamp_workers(
            requested, set(preload_languages), _estimate_audio_runs(raw, max_chars)
        )
        if parallel_window > 0:
            window = max(parallel_window, workers)
            if window != parallel_window:
                logger.info(
                    "--parallel-window %d clamped to %d (>= workers)", parallel_window, window
                )
        else:
            window = 2 * workers
        cache_kwargs = _cache_kwargs(
            temperature, sampler_decode_steps, noise_clamp, eos_threshold, quantize
        )
        from pocket_tts_stream.tts_parallel import create_parallel_pool

        pool = create_parallel_pool(
            cache_kwargs, preload_languages, workers, frames_after_eos, max_tokens
        )
        for _ in range(workers):
            pool.submit(time.sleep, 0)
        pool_started_at = time.perf_counter()
        logger.info(
            "parallel mode: pre-warming %d worker(s) on %s while the default "
            "model loads and build_runs constructs the runs",
            workers,
            sorted(preload_languages),
        )

    try:
        if not dry:
            # R16(3): fast-fail on a missing --voice file BEFORE any model
            # download.
            voice_error = _validate_default_voice(voice, normalized_language, index)
            if voice_error is not None:
                _fail(voice_error)
            # R16(4): validate the default language and pre-load its model
            # (the pool's workers pre-warm the same languages concurrently).
            if _known_language(normalized_language) is None:
                _fail(f"unknown language {language!r}; expected a known language code or name")
            try:
                model_cache.get(normalized_language)
            except ModelLoadError as exc:
                _fail(f"failed to load model for {language!r}: {exc.reason}")

        # R16(5): build the runs — the resolver re-resolves the default voice
        # (a cache hit for the pre-loaded model) without re-downloading it.
        runs = build_runs(
            raw,
            voice,
            style,
            normalized_language,
            voices_dir,
            expand_contractions,
            model_cache,
            index,
            emoji_mode=emoji_mode,
            normalize_on=not no_normalize,
            chunk_mode=mode,
            max_chars=max_chars,
            ellipsis_pause=not no_ellipsis_pause,
        )

        # Subtitles (WAV mode only): a pure side channel driven by the per-run
        # (index, samples) callback - the writers never touch the audio.
        _subtitle_writers: list[SubtitleWriter] = []
        if subtitles != "off":
            if dry:
                logger.info("skipping subtitles in --dry mode")
            elif pcm_out:
                logger.warning("subtitles ignored with --pcm-out")
            else:
                for fmt in ("srt", "vtt"):
                    if subtitles not in (fmt, "both"):
                        continue
                    writer = SubtitleWriter(
                        kind=fmt,
                        mode=subtitle_cues,
                        runs=runs,
                        language=normalized_language,
                        voice=voice,
                        seed=seed,
                    )
                    writer.open(Path(output).with_suffix("." + fmt))
                    _subtitle_writers.append(writer)

        if dry or print_chunks:
            _print_runs(runs)
        if dry:
            return

        # Experimental parallel routing: the pool above carries the pre-warmed
        # workers; the CLI's warm cache feeds the head fast path (no fresh
        # parent cache build on TTFB).
        parallel_source: _ChunkSource | None = None
        # D7 (count only): tts_parallel classifies pause / empty /
        # no-usable-state runs inline, so they are not pool jobs.
        audio_count = sum(
            1
            for run in runs
            if run.kind != "pause"
            and run.text.strip()
            and run.state is not None
            and run.language is not None
        )
        if pool is not None:
            from pocket_tts_stream.tts_parallel import tts_run_parallel

            logger.info(
                "parallel mode: %d worker(s) for %d audio run(s), window %d "
                "(pool pre-warm started %.1fs ago)",
                workers,
                audio_count,
                window,
                time.perf_counter() - pool_started_at,
            )

            def _parallel_source(
                on_run_done: Callable[[int, int], None] | None,
            ) -> Iterator[np.ndarray]:
                return tts_run_parallel(
                    runs,
                    cache_kwargs,
                    workers=workers,
                    window=window,
                    seed=seed,
                    on_run_done=on_run_done,
                    frames_after_eos=frames_after_eos,
                    max_tokens=max_tokens,
                    head_model_cache=model_cache,
                    pool=pool,
                )

            parallel_source = _parallel_source

        gen_started = time.perf_counter()
        if pcm_out:
            total_samples = _write_pcm(
                runs,
                model_cache,
                frames_after_eos,
                max_tokens,
                parallel_source=parallel_source,
                postproc=plan,
            )
        else:
            total_samples = _write_wav(
                output,
                runs,
                model_cache,
                frames_after_eos,
                max_tokens,
                subtitle_writers=_subtitle_writers or None,
                parallel_source=parallel_source,
                postproc=plan,
            )
        if not isinstance(total_samples, int):
            total_samples = 0
        wall_ms = int((time.perf_counter() - gen_started) * 1000)
        audio_ms = int(total_samples * 1000 / _SINK_RATE)
        ratio = (audio_ms / wall_ms) if wall_ms > 0 else 0.0
        logger.info(
            "Generated: %d ms of audio in %d ms so %.2fx faster than real-time",
            audio_ms,
            wall_ms,
            ratio,
        )
    finally:
        if pool is not None:
            from pocket_tts_stream.tts_parallel import _close_pool

            # Safety net for every exit path after creation (build_runs
            # failure, abort, Ctrl-C): kill + shutdown without waiting. The
            # executor normally already consumed (closed) the pool at that
            # point, so this is an idempotent no-op there.
            _close_pool(pool)
