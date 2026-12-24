"""Stream long text (book-length) through pocket-tts to a .wav file.

Splits text into chunks (by default at paragraph boundaries), generates audio
for each chunk while preserving voice continuity via model state, and streams
all chunks into a single WAV file.
"""

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import torch
from pocket_tts import TTSModel
from pocket_tts.data.audio import StreamingWAVWriter
from pocket_tts.default_parameters import (
    DEFAULT_EOS_THRESHOLD,
    DEFAULT_FRAMES_AFTER_EOS,
    DEFAULT_NOISE_CLAMP,
    DEFAULT_SAMPLER_DECODE_STEPS,
    MAX_TOKEN_PER_CHUNK,
)
from pocket_tts.models.tts_model import export_model_state

logger = logging.getLogger(__name__)


_ABBREVIATIONS = {
    "Dr",
    "Mr",
    "Mrs",
    "Ms",
    "Sr",
    "Jr",
    "St",
    "vs",
    "etc",
    "Prof",
    "M",
    "Mme",
    "Mlle",
    "av",
    "n°",
    "vol",
    "p",
    "pp",
    "fig",
    "ex",
    "cf",
}


def _split_on_sentences(text: str) -> list[str]:
    """Split text at sentence boundaries (. ? !).

    Keeps the punctuation with the preceding sentence.  Does NOT split on
    known abbreviations (Dr., Mr., etc.).  Splits before capital letters,
    emojis, or whitespace.
    """
    pattern = re.compile(r"([.!?])\s+(?=[A-ZÀ-Ž\U0001F000-\U0001FFFF]|[a-z])")
    chunks = []
    cursor = 0

    for m in pattern.finditer(text):
        word_before = re.search(r"(\w+)\s*$", text[: m.start()])
        if word_before and word_before.group(1) in _ABBREVIATIONS:
            continue

        sentence = text[cursor : m.end(1)].strip()
        if sentence:
            chunks.append(sentence)
        cursor = m.end()

    tail = text[cursor:].strip()
    if tail:
        chunks.append(tail)

    return chunks


def _text_len(s: str) -> int:
    """Length of text with pause tokens stripped."""
    return len(_PAUSE_RE.sub("", s))


def _split_long_sentence(sentence: str, threshold: int) -> list[str]:
    """Split a long sentence on ';' and ','. Parts < 5 chars merge with predecessor."""
    if _text_len(sentence) <= threshold:
        return [sentence]
    parts = re.split(r"(;|,)\s*", sentence)
    result = []
    buf = parts[0].rstrip()
    for i in range(1, len(parts), 2):
        delim = parts[i]
        text = parts[i + 1].strip() if i + 1 < len(parts) else ""
        # If nothing follows the delimiter, attach it to the previous part
        if not text:
            if buf:
                buf = buf + delim
            continue
        # Attach delimiter to previous part
        if buf:
            result.append(buf + delim)
        buf = text
    if buf:
        result.append(buf)
    # Merge tiny parts with predecessor
    merged = [result[0]]
    for p in result[1:]:
        if len(p) < 5 and merged:
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return [p for p in merged if p]


def split_text_into_chunks(text: str, chunk_size: int) -> list[str]:
    """Split text into sentence-level chunks.

    1. Strip guillemets (not pronounced), keep content inside.
    2. Replace ... with <|pause|> (ellipsis = pause).
    3. Split on sentence boundaries (. ? !).
    4. Long sentences (>chunk_size) split on ';' and ','.
    5. Batch short segments into chunks up to chunk_size (pauses don't count).
    """
    cleaned = text.replace("«", "").replace("»", "")
    cleaned = cleaned.replace("...", " <|pause|> ")
    cleaned = " ".join(cleaned.split())

    sentences = _split_on_sentences(cleaned)

    # Split long sentences
    segments = []
    for sentence in sentences:
        s = sentence.strip()
        if not s:
            continue
        parts = _split_long_sentence(s, chunk_size)
        segments.extend(parts)

    # Batch segments into chunks (pauses don't count toward size)
    chunks = []
    current = ""
    for seg in segments:
        if not current:
            current = seg
        elif _text_len(current) + _text_len(seg) <= chunk_size:
            current = current + " " + seg
        else:
            chunks.append(current)
            current = seg
    if current:
        chunks.append(current)

    return chunks


# --- Pause token support ---

_DEFAULT_PAUSE_MS = 250
_PAUSE_RE = re.compile(r"<\|pause(?::(\d+))?\|>")


def _make_silence(sample_rate: int, milliseconds: int):
    n = max(0, int(round(milliseconds / 1000 * sample_rate)))
    import torch

    return torch.zeros(n, dtype=torch.float32)


def parse_text_with_pauses(text: str) -> list[tuple[str, str | int]]:
    """Parse pause tokens from *text* and return an event list.

    Trailing punctuation after <|pause|> is moved before the pause
    so the output reads ", <|pause|>" instead of "<|pause|>,".
    """
    events: list[tuple[str, str | int]] = []
    cursor = 0

    for m in _PAUSE_RE.finditer(text):
        chunk = text[cursor : m.start()]

        # Move trailing punctuation before the pause
        punct = ""
        offset = 0
        while m.end() + offset < len(text):
            ch = text[m.end() + offset]
            if not re.match(r"[\s,;:\-–—]", ch):
                break
            punct += ch
            offset += 1

        if chunk or punct:
            events.append(("text", chunk + punct))

        ms = int(m.group(1)) if m.group(1) else _DEFAULT_PAUSE_MS
        events.append(("pause", ms))
        cursor = m.end() + len(punct)

    tail = text[cursor:]
    if tail:
        events.append(("text", tail))

    return events


def generate_stream(
    text: str,
    output_path: str,
    voice: str,
    language: str,
    chunk_size: int,
    reset_every: int | None,
    copy_state: bool,
    sampler_decode_steps: int,
    temperature: float | None,
    noise_clamp: float | None,
    eos_threshold: float,
    frames_after_eos: int | None,
    max_tokens: int,
    quantize: bool,
    quiet: bool,
    print_chunks: bool,
    dry_run: bool,
    seed: int | None,
):
    log_level = logging.ERROR if quiet else logging.INFO
    logging.basicConfig(level=log_level, format="%(message)s")

    chunks = split_text_into_chunks(text, chunk_size)
    logger.info("Text split into %d chunks", len(chunks))

    if dry_run:
        for idx, chunk in enumerate(chunks, 1):
            logger.info("Chunk %d/%d (%d chars) ...", idx, len(chunks), len(chunk))
            events = parse_text_with_pauses(chunk)
            seg_idx = 0
            for kind, value in events:
                if kind == "text":
                    if str(value).strip():
                        logger.info(
                            "  segment[%d]: %s", seg_idx, repr("  " + str(value).strip() + "  ")
                        )
                        seg_idx += 1
                else:
                    logger.info("  segment[%d]: [pause %dms]", seg_idx, int(value))
                    seg_idx += 1
        return

    logger.info("Loading model (%s)...", language)
    model = TTSModel.load_model(
        language=language,
        temp=temperature,
        sampler_decode_steps=sampler_decode_steps,
        noise_clamp=noise_clamp,
        eos_threshold=eos_threshold,
        quantize=quantize,
    )

    logger.info("Loading voice: %s", voice)

    voice_to_load = voice
    cache_path = None
    if voice and not voice.endswith(".safetensors"):
        vp = Path(voice) if not voice.startswith(("http://", "https://", "hf://")) else None
        if vp and vp.suffix.lower() in {".wav", ".mp3", ".ogg", ".flac"}:
            cache_path = vp.with_suffix(".safetensors")
            if cache_path.exists():
                logger.info("Loading cached voice state from %s", cache_path)
                voice_to_load = str(cache_path)

    voice_state = model.get_state_for_audio_prompt(voice_to_load)

    if cache_path is not None and not cache_path.exists():
        logger.info("Caching voice state to %s", cache_path)
        export_model_state(voice_state, str(cache_path))

    out = open(output_path, "wb")
    writer = StreamingWAVWriter(out, model.sample_rate)
    writer.write_header(model.sample_rate)

    if seed is not None:
        torch.manual_seed(seed)
        logger.info("RNG seed set to %d", seed)

    total_start = time.monotonic()
    model_state = voice_state
    chunk_idx = 0

    try:
        for chunk in chunks:
            chunk_idx += 1

            if reset_every and chunk_idx > 1 and (chunk_idx - 1) % reset_every == 0:
                logger.info("Chunk %d: resetting model state (re-encoding voice)", chunk_idx)
                model_state = voice_state

            logger.info("Chunk %d/%d (%d chars) ...", chunk_idx, len(chunks), len(chunk))
            t0 = time.monotonic()

            events = parse_text_with_pauses(chunk)

            if print_chunks:
                seg_idx = 0
                for kind, value in events:
                    if kind == "text":
                        seg = str(value).strip().rstrip(",;:").strip()
                        if seg:
                            logger.info("  segment[%d]: %s", seg_idx, repr("  " + seg + "  "))
                            seg_idx += 1
                    else:
                        logger.info("  segment[%d]: [pause %dms]", seg_idx, int(value))
                        seg_idx += 1

            for kind, value in events:
                if kind == "text":
                    segment = str(value).strip().rstrip(",;:").strip()
                    if not segment:
                        continue
                    segment = "  " + segment + "  "
                    for audio_chunk in model.generate_audio_stream(
                        model_state=model_state,
                        text_to_generate=segment,
                        frames_after_eos=frames_after_eos,
                        max_tokens=max_tokens,
                        copy_state=copy_state,
                    ):
                        writer.write_pcm_data(audio_chunk)
                else:
                    ms = int(value)
                    silence = _make_silence(model.sample_rate, ms)
                    writer.write_pcm_data(silence)

            elapsed = time.monotonic() - t0
            logger.info("  done in %.1fs", elapsed)

    finally:
        writer.finalize()
        out.close()

    total_elapsed = time.monotonic() - total_start
    logger.info("-" * 40)
    logger.info("Written to %s", output_path)
    logger.info("Total time: %.1fs", total_elapsed)


def main():
    p = argparse.ArgumentParser(description="Stream long text through pocket-tts to a .wav file.")
    p.add_argument(
        "text",
        nargs="?",
        default="-",
        help=(
            "Text source: file path (.txt/.md), inline text, or '-' for stdin (default). "
            "When omitted, reads from stdin pipe."
        ),
    )
    p.add_argument(
        "-o", "--output", default="output.wav", help="Output WAV path (default: output.wav)"
    )
    p.add_argument(
        "-v",
        "--voice",
        default=None,
        help=(
            "Voice source: predefined name ('alba', 'estelle', …), "
            "path to .wav/.safetensors, or hf:// URL. "
            "Defaults to the language's built-in voice."
        ),
    )
    p.add_argument(
        "-l",
        "--language",
        default="french_24l",
        help=(
            "Language model: english, english_2026-04, english_2026-01, "
            "french_24l, german_24l, spanish_24l, portuguese, italian (default: french_24l)"
        ),
    )
    p.add_argument(
        "-c",
        "--chunk-size",
        type=int,
        default=120,
        help="Max chars per sentence before splitting on ';' and ',' (default: 120).",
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
        "--sampler-decode-steps",
        "--lsd-decode-steps",  # deprecated alias for backward compatibility
        type=int,
        default=DEFAULT_SAMPLER_DECODE_STEPS,
        help=(
            f"Sampler decode steps (default: {DEFAULT_SAMPLER_DECODE_STEPS}). "
            "More steps = higher quality but slower. "
            "(--lsd-decode-steps is a deprecated alias for this flag.)"
        ),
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
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible generation (default: random each run)",
    )
    p.add_argument("-q", "--quiet", action="store_true", help="Suppress INFO logging")
    p.add_argument(
        "--print-chunks",
        action="store_true",
        help="Print each chunk and its segments (text/pause) before generating audio",
    )
    p.add_argument(
        "--dry",
        action="store_true",
        help="Print chunks only, skip model loading and audio generation",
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
        sampler_decode_steps=args.sampler_decode_steps,
        temperature=args.temperature,
        noise_clamp=noise_clamp,
        eos_threshold=args.eos_threshold,
        frames_after_eos=frames_after_eos,
        max_tokens=args.max_tokens,
        quantize=args.quantize,
        quiet=args.quiet,
        print_chunks=args.print_chunks,
        dry_run=args.dry,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
