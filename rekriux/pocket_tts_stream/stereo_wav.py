"""Local stereo WAV writer + interleaved stereo PCM: mirrors of the mono sinks.

``StreamingWAVWriter`` (vendored at
``.venv/lib/python3.12/site-packages/pocket_tts/data/audio.py``) is the mono
streaming sink; ``StereoWAVWriter`` mirrors it with the ONLY change being the
channel count (2 instead of 1), so stereo output keeps the identical streaming
semantics: first-chunk buffering driven by ``FIRST_CHUNK_LENGTH_SECONDS`` (read
at import time exactly like the vendored module — same env var, same default),
the 200 ms silence finalize tail (same sample count as mono, doubled byte
count), and the unseekable-stream ``_patchheader`` no-op that keeps piped
output from ever being re-seeked. The vendored file is never patched — mirror
only.

``stereo_pcm_bytes`` is the interleaved int16 L/R converter both stereo sinks
share: an ``(N, 2)`` float L/R chunk becomes 4 bytes per mono sample, L first.

numpy on top of the stdlib ``wave`` module — no new dependencies.
"""

from __future__ import annotations

import os
import wave

import numpy as np

__all__ = ["FIRST_CHUNK_LENGTH_SECONDS", "StereoWAVWriter", "stereo_pcm_bytes"]

#: First-chunk buffering threshold in seconds, read at import time exactly
#: like the vendored mono writer (same env var, same default) so both sinks
#: buffer identically.
FIRST_CHUNK_LENGTH_SECONDS = float(os.environ.get("FIRST_CHUNK_LENGTH_SECONDS", "0"))

#: Stereo sink layout: 2 channels, 16-bit samples (2 bytes) -> 4 bytes/frame.
_CHANNELS: int = 2
_BYTES_PER_SAMPLE: int = 2


def _is_seekable(obj) -> bool:
    """Mirror of the vendored ``_is_seekable`` helper."""
    seekable = getattr(obj, "seekable", None)
    if seekable is not None:
        try:
            return bool(seekable())
        except OSError:
            return False
    return all(hasattr(obj, attr) for attr in ("seek", "tell"))


def stereo_pcm_bytes(pairs: np.ndarray) -> bytes:
    """Convert one ``(N, 2)`` float L/R chunk to interleaved int16 L/R bytes.

    Clip to [-1, 1], scale to int16 (truncate, matching the mono sinks), and
    emit the C-order row bytes ``[L0, R0, L1, R1, ...]`` — 4 bytes per mono
    sample. Raises ``ValueError`` for a non-``(N, 2)`` chunk.
    """
    samples = np.asarray(pairs)
    if samples.ndim != 2 or samples.shape[1] != _CHANNELS:
        raise ValueError(f"stereo_pcm_bytes expects an (N, 2) L/R chunk, got shape {samples.shape}")
    pcm = np.clip(samples, -1.0, 1.0)
    return (pcm * 32767.0).astype(np.int16).tobytes()


class StereoWAVWriter:
    """WAV writer using Python's standard library wave module.

    Two-phase like the vendored mono writer: ``write_header`` opens the wave
    writer (drivers always call it before the data methods).
    """

    def __init__(self, output_stream, sample_rate: int):
        self.output_stream = output_stream
        self.sample_rate = sample_rate
        self.wave_writer: wave.Wave_write | None = None
        self.first_chunk_buffer: list[bytes] | None = []
        self.is_seekable = _is_seekable(output_stream)

    def write_header(self, sample_rate: int):
        """Initialize WAV writer with header."""
        # For stdout streaming, we need to handle the unseekable stream case
        # The wave module supports unseekable streams since Python 3.4
        # (closed in finalize(), never a with-block — streaming lifetime)
        self.wave_writer = wave.open(self.output_stream, "wb")  # noqa: SIM115 — closed in finalize()
        self.wave_writer.setnchannels(_CHANNELS)  # Stereo (the only change vs. the mono sink)
        self.wave_writer.setsampwidth(_BYTES_PER_SAMPLE)  # 16-bit
        self.wave_writer.setframerate(sample_rate)
        if not self.is_seekable:
            self.wave_writer.setnframes(1_000_000_000)

    def write_pcm_data(self, pairs: np.ndarray):
        """Write PCM data using wave module."""
        # Convert to interleaved int16 PCM bytes (L/R, 2 bytes each)
        chunk_bytes = stereo_pcm_bytes(pairs)

        if self.first_chunk_buffer is not None:
            self.first_chunk_buffer.append(chunk_bytes)
            total_length = sum(len(c) for c in self.first_chunk_buffer)
            target_length = (
                int(self.sample_rate * FIRST_CHUNK_LENGTH_SECONDS) * _BYTES_PER_SAMPLE * _CHANNELS
            )  # 2 bytes per sample x 2 channels
            if total_length < target_length:
                return
            self._flush()
            return

        # Use writeframesraw to avoid frame count validation for streaming
        writer = self.wave_writer
        assert writer is not None, "write_header() must be called before write_pcm_data()"
        writer.writeframesraw(chunk_bytes)

    def _flush(self):
        if self.first_chunk_buffer is not None:
            writer = self.wave_writer
            assert writer is not None, "write_header() must be called before _flush()"
            writer.writeframesraw(b"".join(self.first_chunk_buffer))
            self.first_chunk_buffer = None

    def finalize(self):
        """Close the wave writer."""
        self._flush()

        # Let's add 200ms of silence to ensure proper playback
        silence_duration_sec = 0.2
        num_silence_samples = int(self.sample_rate * silence_duration_sec)

        writer = self.wave_writer
        assert writer is not None, "write_header() must be called before finalize()"
        writer.writeframesraw(bytes(num_silence_samples * _BYTES_PER_SAMPLE * _CHANNELS))

        # do not update the header for unseekable streams
        if not self.is_seekable:
            # setattr: wave.Wave_write has no declared _patchheader attribute
            setattr(writer, "_patchheader", lambda: None)  # noqa: B010 — the vendored patch trick
        writer.close()
