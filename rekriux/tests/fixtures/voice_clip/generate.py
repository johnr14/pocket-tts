"""Generate synthetic ref-audio fixtures for the voice-clip tests.

Run from the repo root:

    uv run python tests/fixtures/voice_clip/generate.py

All fixtures are 24 kHz (DEFAULT_SINK_RATE) mono int16 WAVs written with the
stdlib `wave` module. Noise uses numpy's PCG64 generator with seed 20260910.
"""

import wave
from pathlib import Path

import numpy as np

from pocket_tts_stream.paths import DEFAULT_SINK_RATE

SR = DEFAULT_SINK_RATE  # 24000
SEED = 20260910
HERE = Path(__file__).parent


def write_wav(name: str, samples: np.ndarray) -> None:
    assert samples.ndim == 1 and samples.dtype == np.int16
    with wave.open(str(HERE / name), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(samples.tobytes())


def speech_like(n: int, rng: np.random.Generator) -> np.ndarray:
    """Varying tone + amplitude envelope, speech-like, never silent."""
    t = np.arange(n) / SR
    f0 = 140 + 60 * np.sin(2 * np.pi * t / 3.1)  # slow pitch drift
    phase = 2 * np.pi * np.cumsum(f0) / SR
    env = 0.35 + 0.3 * np.abs(np.sin(2 * np.pi * t / 1.7))
    sig = env * np.sin(phase)
    sig += 0.1 * env * rng.standard_normal(n)  # breathy noise
    return (32767 * np.clip(sig, -1.0, 1.0)).astype(np.int16)


def main() -> None:
    rng = np.random.default_rng(SEED)

    # (a) 31 s with a 400 ms digital-silence pocket centered at 28 s
    n = 31 * SR
    a = speech_like(n, rng)
    pocket = int(0.4 * SR)  # 9600 samples, 27.8s..28.2s
    start = 28 * SR - pocket // 2
    a[start : start + pocket] = 0
    write_wav("long_silence.wav", a)

    # (b) 31 s continuous, no sub-threshold region anywhere
    n = 31 * SR
    b = speech_like(n, rng)
    b += (rng.standard_normal(n) * 200).astype(np.int16)  # keep RMS well above -40 dB
    write_wav("long_no_silence.wav", b)

    # (c) exactly int(30*SR) samples
    write_wav("boundary_30s.wav", speech_like(30 * SR, rng))

    # (d) 10 s speech-like
    write_wav("short_10s.wav", speech_like(10 * SR, rng))

    print(f"seed={SEED} sr={SR} fixtures written to {HERE}")


if __name__ == "__main__":
    main()
