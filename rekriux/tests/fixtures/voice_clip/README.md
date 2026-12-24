# voice_clip fixtures

Synthetic 24 kHz mono int16 WAVs for the voice-ref 30 s clip tests.

| File | Frames | Content |
|---|---|---|
| `long_silence.wav` | 744000 (31 s) | speech-like tone with a 400 ms digital-silence pocket centered at 28 s (27.8–28.2 s) |
| `long_no_silence.wav` | 744000 (31 s) | continuous speech-like signal + noise; no sub-threshold region in 25–30 s |
| `boundary_30s.wav` | 720000 (exactly `int(30*24000)`) | speech-like |
| `short_10s.wav` | 240000 (10 s) | speech-like |

Generation: `uv run python tests/fixtures/voice_clip/generate.py`
(numpy PCG64, seed `20260910`, sink rate from `pocket_tts_stream.paths.DEFAULT_SINK_RATE`).
