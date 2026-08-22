"""Stream long text (book-length) through pocket-tts to a .wav file.

Splits text into chunks (by default at paragraph boundaries), generates audio
for each chunk while preserving voice continuity via model state, and streams
all chunks into a single WAV file.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from pocket_tts import TTSModel
from pocket_tts.data.audio import StreamingWAVWriter
from pocket_tts.default_parameters import (
    DEFAULT_EOS_THRESHOLD,
    DEFAULT_FRAMES_AFTER_EOS,
    DEFAULT_LSD_DECODE_STEPS,
    DEFAULT_NOISE_CLAMP,
    MAX_TOKEN_PER_CHUNK,
)

logger = logging.getLogger(__name__)


def split_text_into_chunks(text: str, chunk_size: int) -> list[str]:
    """Split text into chunks of at most `chunk_size` paragraphs.

    Paragraphs are separated by blank lines (\\n\\n).  Single-line breaks
    inside a paragraph are collapsed to spaces so they survive the TTS
    pipeline (which strips newlines anyway).
    """
    raw_paragraphs = text.split("\n\n")
    paragraphs = []
    for p in raw_paragraphs:
        cleaned = " ".join(p.split())
        if cleaned.strip():
            paragraphs.append(cleaned.strip())

    chunks = []
    current = []
    current_count = 0
    for para in paragraphs:
        current.append(para)
        current_count += 1
        if current_count >= chunk_size:
            chunks.append(" ".join(current))
            current = []
            current_count = 0
    if current:
        chunks.append(" ".join(current))
    return chunks


def generate_stream(
    text: str,
    output_path: str,
    voice: str,
    language: str,
    chunk_size: int,
    reset_every: int | None,
    copy_state: bool,
    lsd_decode_steps: int,
    temperature: float | None,
    noise_clamp: float | None,
    eos_threshold: float,
    frames_after_eos: int | None,
    max_tokens: int,
    quantize: bool,
    quiet: bool,
):
    log_level = logging.ERROR if quiet else logging.INFO
    logging.basicConfig(level=log_level, format="%(message)s")

    logger.info("Loading model (%s)...", language)
    model = TTSModel.load_model(
        language=language,
        temp=temperature,
        lsd_decode_steps=lsd_decode_steps,
        noise_clamp=noise_clamp,
        eos_threshold=eos_threshold,
        quantize=quantize,
    )

    logger.info("Loading voice: %s", voice)
    voice_state = model.get_state_for_audio_prompt(voice)

    chunks = split_text_into_chunks(text, chunk_size)
    logger.info("Text split into %d chunks (%d paragraphs each)", len(chunks), chunk_size)

    out = open(output_path, "wb")
    writer = StreamingWAVWriter(out, model.sample_rate)
    writer.write_header(model.sample_rate)

    total_start = time.monotonic()
    model_state = voice_state
    chunk_idx = 0

    try:
        for chunk in chunks:
            chunk_idx += 1

            if reset_every and chunk_idx > 1 and (chunk_idx - 1) % reset_every == 0:
                logger.info(
                    "Chunk %d: resetting model state (re-encoding voice)", chunk_idx
                )
                model_state = voice_state

            logger.info(
                "Chunk %d/%d (%d chars) ...", chunk_idx, len(chunks), len(chunk)
            )
            t0 = time.monotonic()

            for audio_chunk in model.generate_audio_stream(
                model_state=model_state,
                text_to_generate=chunk,
                frames_after_eos=frames_after_eos,
                max_tokens=max_tokens,
                copy_state=copy_state,
            ):
                writer.write_pcm_data(audio_chunk)

            elapsed = time.monotonic() - t0
            logger.info(
                "  done in %.1fs", elapsed
            )

    finally:
        writer.finalize()
        out.close()

    total_elapsed = time.monotonic() - total_start
    logger.info("-" * 40)
    logger.info("Written to %s", output_path)
    logger.info("Total time: %.1fs", total_elapsed)


def main():
    p = argparse.ArgumentParser(
        description="Stream long text through pocket-tts to a .wav file."
    )
    p.add_argument(
        "text",
        nargs="?",
        default="-",
        help=(
            "Text source: file path (.txt/.md), inline text, or '-' for stdin (default). "
            "When omitted, reads from stdin pipe."
        ),
    )
    p.add_argument("-o", "--output", default="output.wav", help="Output WAV path (default: output.wav)")
    p.add_argument(
        "-v", "--voice",
        default=None,
        help=(
            "Voice source: predefined name ('alba', 'estelle', …), "
            "path to .wav/.safetensors, or hf:// URL. "
            "Defaults to the language's built-in voice."
        ),
    )
    p.add_argument(
        "-l", "--language",
        default="french_24l",
        help=(
            "Language model: english, english_2026-04, english_2026-01, "
            "french_24l, german_24l, spanish_24l, portuguese, italian (default: french_24l)"
        ),
    )
    p.add_argument(
        "-c", "--chunk-size",
        type=int,
        default=5,
        help="Paragraphs per TTS chunk (default: 5). Larger = fewer resets, more memory.",
    )
    p.add_argument(
        "--reset-every",
        type=int,
        default=None,
        help=(
            "Reset model state every N chunks to cap KV-cache memory. "
            "Cost: brief voice discontinuity at each reset. "
            "Default: never reset (unbounded memory for very long texts)."
        ),
    )
    p.add_argument(
        "--no-copy-state",
        action="store_true",
        help=(
            "Pass model state in-place between chunks (copy_state=False). "
            "Keeps KV cache continuity but grows memory. Use --reset-every to cap."
        ),
    )
    p.add_argument(
        "--lsd-decode-steps",
        type=int,
        default=DEFAULT_LSD_DECODE_STEPS,
        help=f"LSD decode steps (default: {DEFAULT_LSD_DECODE_STEPS}). More = higher quality, slower.",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (default: model config)",
    )
    p.add_argument(
        "--noise-clamp",
        default=argparse.SUPPRESS,
        help=f"Noise clamp (default: {DEFAULT_NOISE_CLAMP})",
    )
    p.add_argument(
        "--eos-threshold",
        type=float,
        default=DEFAULT_EOS_THRESHOLD,
        help=f"EOS threshold (default: {DEFAULT_EOS_THRESHOLD})",
    )
    p.add_argument(
        "--frames-after-eos",
        default=argparse.SUPPRESS,
        help=f"Frames after EOS (default: {DEFAULT_FRAMES_AFTER_EOS})",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_TOKEN_PER_CHUNK,
        help=f"Max tokens per generation chunk (default: {MAX_TOKEN_PER_CHUNK})",
    )
    p.add_argument(
        "--quantize",
        action="store_true",
        help="Apply int8 quantization (~48%% less memory, ~27%% faster on x86)",
    )
    p.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress INFO logging",
    )

    args = p.parse_args()

    if args.text is None or args.text == "-":
        text = sys.stdin.read()
    else:
        try:
            if Path(args.text).is_file():
                text = Path(args.text).read_text(encoding="utf-8")
            else:
                text = args.text
        except OSError:
            text = args.text

    noise_clamp_raw = getattr(args, "noise_clamp", None)
    noise_clamp = float(noise_clamp_raw) if noise_clamp_raw is not None else DEFAULT_NOISE_CLAMP

    frames_raw = getattr(args, "frames_after_eos", None)
    frames_after_eos = int(frames_raw) if frames_raw is not None else DEFAULT_FRAMES_AFTER_EOS

    generate_stream(
        text=text,
        output_path=args.output,
        voice=args.voice,
        language=args.language,
        chunk_size=args.chunk_size,
        reset_every=args.reset_every,
        copy_state=not args.no_copy_state,
        lsd_decode_steps=args.lsd_decode_steps,
        temperature=args.temperature,
        noise_clamp=noise_clamp,
        eos_threshold=args.eos_threshold,
        frames_after_eos=frames_after_eos,
        max_tokens=args.max_tokens,
        quantize=args.quantize,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main()