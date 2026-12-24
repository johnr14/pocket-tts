"""Per-sample synthesis driver for the WER eval harness (todo 5).

Turns one corpus sample (a voice-reference audio file) plus its reference
text into a 24 kHz mono WAV, through the same pipeline the CLI drives:
``build_runs`` (the sole run-construction entry) -> ``tts_run`` (the shared
streaming executor, which skips unusable runs as silence) ->
``StreamingWAVWriter`` (the same mono sink the CLI writes; it appends a
200 ms finalize tail, so the file holds ``synthesized + 4800`` samples).

Models load once per language into the module-level :data:`MODEL_CACHE` and
every sample reuses them — never reloaded per run or per sample. The pinned
generation parameters are the CLI's defaults, resolved the same way:
``ModelCache()`` defaults (``sampler_decode_steps=1``, ``noise_clamp=None``,
``eos_threshold=-4.0``, no ``temp`` — pocket-tts' own default applies — and
``quantize=False``), ``tts_run`` defaults (``frames_after_eos=None``,
``max_tokens=50``), and ``build_runs`` defaults (paragraph chunking,
``max_chars=120``, emoji ``describe``, normalization on, ellipsis->pause on).
The RNG is seeded exactly once per sample with ``torch.manual_seed(seed)``
(the CLI's D14 analog; default seed 0).

``synthesize_for_sample`` never raises for an unusable run: a run whose
model or state is unavailable is skipped as silence by ``tts_run`` (the
first model load failing degrades to a silent output, the resolver never
raises). A genuinely failing model (re)load raises ``ModelLoadError`` —
the same propagation the CLI maps at its sink; the todo-6 runner catches
it per sample if it wants per-sample isolation.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pocket_tts_stream import paths
from pocket_tts_stream.model_cache import ModelCache
from pocket_tts_stream.tts_run import tts_run
from preprocessing import build_runs

__all__ = ["MODEL_CACHE", "WARNING_NO_EOS", "WARNING_SKIPPED_WORDS", "synthesize_for_sample"]

logger = logging.getLogger(__name__)

#: pocket-tts logger carrying the generation-health warnings (both messages
#: below are emitted from ``pocket_tts.models.tts_model``; attaching at the
#: ``pocket_tts`` parent catches them via propagation whatever the child
#: module layout is).
_POCKET_TTS_LOGGER = "pocket_tts"

#: Warning signatures counted per sample (exact upstream message fragments).
_NO_EOS_SIG = "Maximum generation length reached without EOS"
_SKIP_WORDS_SIG = "generation may skip words"

#: Keys filled into the ``warnings`` out-mapping by ``synthesize_for_sample``.
WARNING_NO_EOS = "no_eos"
WARNING_SKIPPED_WORDS = "skipped_words"

#: The shared model cache for the whole process (the CLI builds one per
#: invocation, the pipecat service one per service): a language's model is
#: loaded once here and reused across samples — never reloaded per run.
#: Construction is import-light (no weights load in ``__init__``). Tests
#: inject a fake-backed cache by monkeypatching this module attribute.
MODEL_CACHE: ModelCache = ModelCache()


class _WarningCounter(logging.Handler):
    """Count pocket-tts generation-health warnings (WARNING and above only).

    Attached to the ``pocket_tts`` logger for one sample's synthesis, then
    detached: ``no_eos`` counts chunks that hit the generation cap without
    EOS (chunk-tail truncation risk), ``skipped_words`` counts overlong
    chunks that may drop words. Never emits anywhere (no formatter, no
    stream) — counting only, so console output is unchanged.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.no_eos = 0
        self.skipped_words = 0

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if _NO_EOS_SIG in message:
            self.no_eos += 1
        if _SKIP_WORDS_SIG in message:
            self.skipped_words += 1


def synthesize_for_sample(
    sample_path: Path,
    text: str,
    language: str = "english_2026-04_24l",
    seed: int = 0,
    *,
    out_wav: Path,
    warnings: dict | None = None,
    chunk_stats: list | None = None,
    best_fast: bool = False,
    run_lines: list | None = None,
) -> Path:
    """Synthesize ``text`` with ``sample_path`` as the voice into ``out_wav``.

    ``sample_path`` is resolved as the CLI's ``--voice`` (same voice-spec
    semantics: a voice-pack id, a predefined name, or an ``hf://``/path
    source — here always a local file), so the sample goes through the same
    a->b->c resolution ``build_runs`` performs. The output is 24 kHz mono
    16-bit PCM WAV (``out_wav`` is written exactly as given; its parent
    directories are created).

    Args:
        sample_path: Voice-reference audio file for the sample. Must exist:
            a nonexistent path raises before any model load or cache touch
            (the CLI's G8 fast-fail).
        text: Reference text to speak (markers supported — the full
            ``build_runs`` surface applies).
        language: Default language model (short code or full name), the
            CLI's ``--language``. Normalized like the CLI (strip + lower).
        seed: RNG seed, applied once per sample via ``torch.manual_seed``
            before generation (default 0 for reproducible eval runs).
        out_wav: Destination WAV path (keyword-only; parent dirs created).
        warnings: Optional mutable mapping filled with the per-sample
            generation-health counts (``WARNING_NO_EOS`` /
            ``WARNING_SKIPPED_WORDS`` keys). Omitted (None) skips counting.
        chunk_stats: Optional list filled with one dict per run (passive
            bookkeeping; omitted (None) costs nothing and changes nothing).
            Keys: ``index`` (run index), ``kind`` (``"audio"``/``"pause"``),
            ``seconds`` (samples / 24000), ``rms`` (sqrt of the mean square,
            0.0 for empty runs), ``text`` (stripped run text, "" for pauses).
            Chunks are attributed to the run open between ``on_run_done``
            callbacks; a skipped run records 0.0 s / 0.0 rms.
        best_fast: Apply the CLI ``--best-fast`` DSP chain (DC block ->
            high-pass -> leveling -> soft clip -> limiter, all on) to every
            chunk, with fresh filter memory per run. Mono only — never the
            CLI's stereo upmix (the eval sink, the transcriber, and the
            ``audio_health`` forensics are mono by contract) and never
            offline stages (they buffer whole runs; WAV-only in the CLI).
            The chain is length-preserving and numpy-only, so no new
            dependency. Changes the audio (and therefore the scores): the
            runner fingerprints this flag.
        run_lines: Optional list filled with one CLI ``--print-chunks``
            format line per run (``run: (...)`` / ``pause: Nms``) in run
            order. Display only — never fingerprinted, never logged.

    Returns:
        The ``out_wav`` path, as written.

    Raises:
        FileNotFoundError: ``sample_path`` does not exist (raised before
            any model is loaded).
        ModelLoadError: A model (re)load genuinely failed mid-stream (the
            ``tts_run`` propagation contract; unusable runs never raise —
            they yield silence).
    """
    sample = Path(sample_path).expanduser()
    # G8 fast-fail: a missing voice sample is a caller error, detected
    # BEFORE any model load or cache touch.
    if not sample.exists():
        raise FileNotFoundError(f"voice sample not found: {sample}")

    # Lazy imports: pocket_tts pulls in torch; keep module import light.
    import numpy as np
    import torch
    from pocket_tts.data.audio import StreamingWAVWriter

    # D14 analog: seed the RNG exactly once per sample, before generation.
    torch.manual_seed(seed)

    # R16(5) parity: build the runs through the sole run-construction
    # entry, with the CLI's default flags (the sample resolved as --voice;
    # a fresh VoicePackIndex over VOICES_ROOT, scanned by build_runs).
    # The warning counter covers run construction + generation (the
    # overlong-chunk warning fires during generation); it is detached in a
    # finally so a failing sample never leaks a handler into the next one.
    counter = _WarningCounter()
    pocket_tts_logger = logging.getLogger(_POCKET_TTS_LOGGER)
    pocket_tts_logger.addHandler(counter)
    # Per-run stats bookkeeping: chunks are attributed to the run open
    # between on_run_done callbacks (tts_run fires it per run, in order,
    # including skipped and pause runs). Sum-of-squares accumulates inline
    # in the existing write loop — no second pass over the samples.
    current: dict | None = None
    sum_sq = 0.0
    n_samples = 0
    index_hint = [0]

    # --best-fast DSP state (mono only); reset at each run boundary below.
    from pocket_tts_stream.postproc import PostprocConfig, PostprocState, process_chunk

    dsp_state = PostprocState(config=PostprocConfig()) if best_fast else None

    def _on_run_done(index: int, samples: int) -> None:
        nonlocal current, sum_sq, n_samples
        if dsp_state is not None:
            dsp_state.reset()
        if chunk_stats is None:
            return
        run = runs[index]
        if current is not None:
            current["index"] = index
            current["kind"] = run.kind
            current["seconds"] = n_samples / paths.DEFAULT_SINK_RATE
            current["rms"] = (sum_sq / n_samples) ** 0.5 if n_samples else 0.0
            current["text"] = run.text.strip() if run.kind == "audio" else ""
            chunk_stats.append(current)
        else:
            # Skipped run: no yields between callbacks -> 0 s, 0 rms.
            chunk_stats.append(
                {
                    "index": index,
                    "kind": run.kind,
                    "seconds": 0.0,
                    "rms": 0.0,
                    "text": run.text.strip() if run.kind == "audio" else "",
                }
            )
        current = None
        sum_sq = 0.0
        n_samples = 0

    def _open_run() -> None:
        nonlocal current
        if chunk_stats is not None and current is None:
            current = {
                "index": index_hint[0],
                "kind": runs[index_hint[0]].kind,
                "seconds": 0.0,
                "rms": 0.0,
                "text": "",
            }
            index_hint[0] += 1

    try:
        runs = build_runs(
            text,
            default_voice=str(sample),
            default_style=None,
            default_language=language.strip().lower(),
            voices_dir=None,
            expand_contractions=False,
            model_cache=MODEL_CACHE,
            voicepack_index=None,
            emoji_mode="describe",
            normalize_on=True,
            chunk_mode="paragraph",
            max_chars=120,
            ellipsis_pause=True,
        )

        if run_lines is not None:
            for run in runs:
                if run.kind == "pause":
                    run_lines.append(f"pause: {run.ms}ms")
                else:
                    run_lines.append(
                        f"run: ({run.language!r}, {run.voice_id!r}, {run.style!r}, {run.text!r})"
                    )

        out = Path(out_wav)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as stream:
            writer = StreamingWAVWriter(stream, paths.DEFAULT_SINK_RATE)
            writer.write_header(paths.DEFAULT_SINK_RATE)
            try:
                # The shared executor: unusable runs yield nothing (silence),
                # well-formed runs are a cache hit on MODEL_CACHE.
                for chunk in tts_run(runs, MODEL_CACHE, on_run_done=_on_run_done):
                    if dsp_state is not None:
                        if chunk.size == 0:
                            continue
                        chunk = process_chunk(chunk, dsp_state)
                    if chunk_stats is not None:
                        _open_run()
                        sum_sq += float(np.square(chunk, dtype=np.float64).sum())
                        n_samples += chunk.size
                    writer.write_pcm_data(torch.from_numpy(chunk))
            finally:
                writer.finalize()
    finally:
        pocket_tts_logger.removeHandler(counter)
    if warnings is not None:
        warnings[WARNING_NO_EOS] = counter.no_eos
        warnings[WARNING_SKIPPED_WORDS] = counter.skipped_words
    logger.info("written to %s", out)
    return out
