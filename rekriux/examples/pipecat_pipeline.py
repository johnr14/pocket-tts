"""Minimal runnable pipecat pipeline: text source -> PocketTTSService -> WAV file.

Wires the pocket-tts-stream pieces into a standard pipecat 1.8 pipeline and
writes the synthesized audio to a WAV file:

    TextSourceProcessor --TTSTextFrame--> PocketTTSService --TTSAudioRawFrame--> TtsDspProcessor --TTSAudioRawFrame--> WavFileSink

Run it (from the repo root):

    uv run python examples/pipecat_pipeline.py
    uv run python examples/pipecat_pipeline.py --text "Hello world" --language fr
    uv run python examples/pipecat_pipeline.py --voice alba --voices-dir ./voices

Notes:

- The first real run downloads the pocket-tts model weights (~1 GB) from the
  HuggingFace hub (``kyutai/pocket-tts``). ``--help`` never does that: it
  exits before any model, voice, or audio work happens.
- ``--voices-dir`` (default ``$POCKET_TTS_VOICES_DIR`` or ``./voices``) holds
  voice packs laid out as ``<voice-id>/speaker_<language>.wav``. Without a
  ``--voice``, the model's built-in voice is used.
- The output is 24 kHz mono int16 WAV -- the model's native rate, so no
  resampling is needed. pipecat's own local audio transport
  (``pipecat.transports.local.audio``) requires PyAudio (the
  ``pipecat-ai[local]`` extra) and opens a physical audio device; this
  example writes to a file instead, so it runs headless.
- After the last audio chunk, pipecat's TTS service waits out its stop-frame
  idle timeout (3 s by default) before closing the audio context, so the file
  is finalized a few seconds after the audio itself is done.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
import wave
from collections.abc import Sequence
from pathlib import Path

# This script lives in examples/, so the project root is not on sys.path when
# it runs as a plain script. Add it before importing the project packages.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import EndFrame, Frame, StartFrame, TTSAudioRawFrame, TTSTextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.services.settings import TTSSettings
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.text.base_text_aggregator import AggregationType

from pocket_tts_stream.model_cache import ModelCache
from pocket_tts_stream.paths import DEFAULT_SINK_RATE, VOICES_ROOT
from pocket_tts_stream.pipecat_postproc import TtsDspProcessor
from pocket_tts_stream.server import PocketTTSService
from pocket_tts_stream.state import VoicePackIndex
from preprocessing import build_runs

SAMPLE_MESSAGE = "Hello! This audio was synthesized by the pocket-tts streaming pipeline."

# Safety net: abort if the pipeline never reports completion.
RUN_TIMEOUT_S = 600.0


class TextSourceProcessor(FrameProcessor):
    """Pushes one ``TTSTextFrame`` per message, then ``EndFrame``.

    Started by the pipeline's ``StartFrame``; the StartFrame is forwarded
    first because the service (a queued processor) only creates its input
    task when it receives one.
    """

    def __init__(self, messages: Sequence[str]) -> None:
        super().__init__(name="text-source", enable_direct_mode=True)
        self._messages = list(messages)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> Frame:
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            await self.push_frame(frame, direction)
            for message in self._messages:
                await self.push_frame(
                    TTSTextFrame(text=message, aggregated_by=AggregationType.SENTENCE), direction
                )
            await self.push_frame(EndFrame(), direction)
        return frame


class WavFileSink(FrameProcessor):
    """Writes every ``TTSAudioRawFrame`` to a WAV file.

    The service does not forward the StartFrame downstream, so the file is
    opened lazily on the first audio frame; on ``EndFrame`` it is closed (an
    EndFrame with no audio at all still yields a valid, empty WAV).
    """

    def __init__(self, path: Path) -> None:
        super().__init__(name="wav-sink", enable_direct_mode=True)
        self._path = path
        self._writer: wave.Wave_write | None = None
        self.sample_rate: int | None = None
        self.bytes_written = 0
        self.done = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> Frame:
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame):
            if self._writer is None:
                self._writer = self._open(frame.sample_rate)
            self._writer.writeframes(frame.audio)
            self.bytes_written += len(frame.audio)
        elif isinstance(frame, EndFrame) and not self.done.is_set():
            if self._writer is None:
                self._writer = self._open(DEFAULT_SINK_RATE)
            self._writer.close()
            self._writer = None
            self.done.set()
        return frame

    def _open(self, sample_rate: int) -> wave.Wave_write:
        self.sample_rate = sample_rate
        writer = wave.open(str(self._path), "wb")  # noqa: SIM115 - kept open until EndFrame
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        return writer


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minimal pipecat pipeline: text source -> PocketTTSService -> WAV file."
    )
    parser.add_argument(
        "--text",
        action="append",
        metavar="MESSAGE",
        help="message to speak; repeatable, one --text per message (default: a sample message)",
    )
    parser.add_argument(
        "--language", default="en", metavar="CODE", help="TTS language code (default: en)"
    )
    parser.add_argument(
        "--voice",
        default=None,
        metavar="VOICE_ID",
        help="voice id from the voice-pack directory (default: the built-in voice)",
    )
    parser.add_argument(
        "--voices-dir",
        default=None,
        metavar="DIR",
        help="voice-pack directory (default: $POCKET_TTS_VOICES_DIR or ./voices)",
    )
    parser.add_argument(
        "--output",
        default="output.wav",
        metavar="FILE",
        help="output WAV file (default: output.wav)",
    )
    return parser.parse_args(argv)


async def run(args: argparse.Namespace) -> int:
    messages = args.text if args.text else [SAMPLE_MESSAGE]
    voices_dir = Path(args.voices_dir) if args.voices_dir else VOICES_ROOT
    output = Path(args.output)

    # Fail fast on an unwritable output instead of discovering it mid-stream.
    try:
        with open(output, "wb"):  # noqa: ASYNC230 - one open/close probe, no streaming I/O
            pass
    except OSError as exc:
        print(f"error: cannot write to {output}: {exc}", file=sys.stderr)
        return 1

    print(
        f"Loading TTS model for language {args.language!r} "
        "(first run downloads it from the HuggingFace hub; this can take a while)..."
    )
    model_cache = ModelCache()
    try:
        model = await asyncio.to_thread(model_cache.get, args.language)
    except Exception as exc:  # noqa: BLE001 - any load failure becomes a clean error
        print(f"error: could not load the TTS model: {exc}", file=sys.stderr)
        return 1
    if model is None:
        print(f"error: no TTS model available for language {args.language!r}", file=sys.stderr)
        return 1

    index = VoicePackIndex(voices_dir)
    index.scan()
    voice = args.voice
    if voice is not None and not index.has_voice(voice):
        print(f"warning: voice {voice!r} not found in {voices_dir}; using the built-in voice")
        voice = None

    # Pre-warm: run the exact resolution path the service will use (model
    # cache + voice-state LRU) before the pipeline starts, so the first
    # generated chunk arrives well inside pipecat's 3 s stop-frame window.
    print("Preparing voice state...")
    try:
        await asyncio.to_thread(
            build_runs,
            messages[0],
            voice,
            None,
            args.language,
            voices_dir,
            False,
            model_cache,
            index,
            emoji_mode="describe",
            normalize_on=True,
        )
    except Exception as exc:  # noqa: BLE001 - a preprocessing failure stays a clean error
        print(f"error: text preprocessing failed: {exc}", file=sys.stderr)
        return 1

    service = PocketTTSService(
        model_cache,
        index,
        default_language=args.language,
        default_voice=voice,
        name="pocket-tts",
        settings=TTSSettings(model="pocket-tts", voice=voice or "default", language=args.language),
    )
    source = TextSourceProcessor(messages)
    dsp = TtsDspProcessor()
    sink = WavFileSink(output)

    pipeline = Pipeline([source, service, dsp, sink])
    clock = SystemClock()
    setup = FrameProcessorSetup(
        clock=clock,
        task_manager=TaskManager(),
        pipeline_worker=None,
        audio_out_sample_rate=DEFAULT_SINK_RATE,
    )

    await pipeline.setup(setup)
    clock.start()

    started = time.monotonic()
    await pipeline.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    try:
        await asyncio.wait_for(sink.done.wait(), timeout=RUN_TIMEOUT_S)
    except TimeoutError:
        print("error: the pipeline did not finish in time; aborting", file=sys.stderr)
        await pipeline.cleanup()
        return 1
    await pipeline.cleanup()

    rate = sink.sample_rate or DEFAULT_SINK_RATE
    audio_seconds = sink.bytes_written / 2 / rate
    print(
        f"Wrote {args.output}: {sink.bytes_written} bytes "
        f"({audio_seconds:.2f}s of audio at {rate} Hz) in {time.monotonic() - started:.1f}s wall time."
    )
    return 0


def main() -> None:
    args = parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
