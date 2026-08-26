# sub-foundation — packaging, paths, ModelCache, Run dataclass

Context: The toolkit is a standalone repo `rekriux/` depending on `pocket-tts`. Before any preprocessing
or CLI work, establish the package skeleton, shared path constants, an LRU+idle `ModelCache`, and the
`Run` dataclass that threads `voice_id`/`style`/`language`/`emoji_mode` through the pipeline.

Deliverables:
- `pyproject.toml` with console script `pocket-tts-stream` and deps (`pocket-tts`, `emoji`, `pipecat` optional).
- `pocket_tts_stream/__init__.py`, `paths.py`, `model_cache.py`, `state.py` (`Run` dataclass).

## Waves
### Wave 1 — foundation
- [ ] 1. Create `pyproject.toml`: name `pocket-tts-stream`, deps `pocket-tts>=<pin>`, `emoji`,
  optional `pipecat[opus]`; console script `pocket-tts-stream = pocket_tts_stream.cli:app`.
  Line length 100, LF. Keep `pocket-tts` CPU-only (no CUDA changes).
- [ ] 2. `paths.py`: `VOICES_ROOT` (env `POCKET_TTS_VOICES_DIR`, default `./voices`),
  `MODELS_DIR` (env `POCKET_TTS_MODELS_DIR`), `DEFAULT_SINK_RATE=24000`. Export as constants.
- [ ] 3. `model_cache.py`: `ModelCache` — LRU(4) + idle-evict(300s); `get(language)` lazy-loads
  `TTSModel.load_model(language_to_model[language])`; `language_to_model` map
  (en=english, fr=french_24l, de=german_24l, es=spanish_24l, it=italian, pt=portuguese).
  MUST reuse one `TTSModel` per language for the session.
- [ ] 4. `state.py`: `Run` dataclass with `voice_id: str|None`, `style: str|None`,
  `language: str`, `emoji_mode: str`, `expand: bool`, `normalize: bool`, `spell: bool`,
  `temperature`, `noise_clamp`, `eos_threshold`, `frames_after_eos`, `max_tokens`, `seed`,
  `quantize`. Also `VoicepackIndex` loader returning `Path|None` for `speaker_<LANG>` / `<style>_<LANG>`.

## Dependencies
None (first wave). Downstream: sub-preprocessing, sub-cli, sub-server import these modules.

## Verification
- `python -c "import pocket_tts_stream.paths, pocket_tts_stream.model_cache, pocket_tts_stream.state"`
  imports cleanly.
- **`tests/test_model_cache.py`**:
  - `test_get_returns_tts_model`: `cache = ModelCache(); model = cache.get('en'); assert isinstance(model, TTSModel)`
  - `test_lru_reuse`: `m1 = cache.get('en'); m2 = cache.get('en'); assert m1 is m2`
  - `test_idle_evict`: use `freezegun` or monkey-patch `time.time()` — set `idle_time=10`, access model,
    advance time 11s, assert model evicted on next access (`cache.get('en')` returns new instance).
- **`tests/test_voicepack_index.py`**:
  - `test_resolve_existing`: create temp dir with `alex/speaker_fr.wav`;
    `assert VoicepackIndex(root).resolve('alex', 'fr') == Path('alex/speaker_fr.wav')`
  - `test_resolve_missing_returns_none`: `assert VoicepackIndex(root).resolve('nobody', 'en') is None`
    (MUST NOT raise — guardrail D11).

## Metis guardrails
- MUST NOT mutate pocket-tts internals.
- `Run` MUST carry `voice_id`/`style` (Metis-flagged gap, now encoded).
- `language_to_model` MUST match verified pocket-tts config names (Metis-flagged).
