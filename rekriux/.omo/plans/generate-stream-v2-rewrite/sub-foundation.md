# sub-foundation — repo scaffold + shared runtime primitives

Context: Standalone git repo in `rekriux/` plus the shared primitives every other workstream imports —
paths, the multilingual `ModelCache`, the `Run` dataclass, and the `VoicePackIndex`. No other workstream
may define these; they are the single source of truth.

Deliverables: `pyproject.toml`, `.gitignore`, `pocket_tts_stream/paths.py`,
`pocket_tts_stream/model_cache.py`, `pocket_tts_stream/state.py`, `pocket_tts_stream/__init__.py`.

## Waves

### Wave 1 — foundation (independent)

### [ ] T1 — `rekriux/` git init + `pyproject.toml` + `.gitignore` [REQ:R12]
**Requirement (WHEN creating the repo, THE SYSTEM SHALL):** a standalone git repo at `rekriux/` with a
`.gitignore` excluding venv, `__pycache__`, `*.wav`, `*.safetensors`, `output.*`, and `.omo/`; `pyproject.toml`
with project name `pocket-tts-stream`, deps `pocket-tts>=2.1.0`, `emoji`, `pipecat-ai`, `torch`, plus a
`[project.scripts]` console entry `pocket-tts-stream = "pocket_tts_stream.cli:app"`, and an empty
`pocket_tts_stream/__init__.py` package marker.

**Acceptance criteria:**
- [a] `git -C rekriux rev-parse --git-dir` succeeds.
- [b] `git -C rekriux check-ignore venv __pycache__ output.wav x.safetensors .omo/` reports each as ignored.
- [c] (DEFERRED to T12 — console entry depends on `cli.py`) `uv run pocket-tts-stream --help` resolves the console script.

**Verification:** `git -C rekriux status` + `git check-ignore` on each pattern.

**Must-NOT-Have:**
- MUST NOT track `*.wav`/`*.safetensors` artifacts or `.omo/` in git.
- MUST NOT name the package `pocket_tts` (collides with the upstream dependency).

### [ ] T2 — `pocket_tts_stream/paths.py` [REQ:R12]
**Requirement:** expose `VOICES_ROOT` (env `POCKET_TTS_VOICES_DIR`, default `./voices`), `MODELS_DIR`
(default `./models`), and `DEFAULT_SINK_RATE = 24000`.

**Acceptance criteria:**
- [a] `VOICES_ROOT` resolves `POCKET_TTS_VOICES_DIR` when set, else `./voices`.
- [b] `DEFAULT_SINK_RATE == 24000`.

**Verification:** `uv run python -c "import pocket_tts_stream.paths as p; print(p.VOICES_ROOT, p.DEFAULT_SINK_RATE)"`.

**Must-NOT-Have:**
- MUST NOT read any other environment variables (no `POCKET_TTS_MODELS_DIR` — cut, A7).

### [ ] T3 — `pocket_tts_stream/model_cache.py` [REQ:R17] [GUARD:G7]
**Requirement (WHEN text contains `<|lang:CODE|>`, THE SYSTEM SHALL):** select the pocket-tts model for that
language via a short-code→full map aligned with pipecat's `LANGUAGE_MAP` — `en→english`, `fr→french_24l`,
`de→german_24l`, `es→spanish_24l`, `it→italian`, `pt→portuguese`; full model names pass through. Models held in
a `ModelCache(max_models=4, idle_time=300, temp=None, lsd_decode_steps=DEFAULT_LSD_DECODE_STEPS,
noise_clamp=DEFAULT_NOISE_CLAMP, eos_threshold=DEFAULT_EOS_THRESHOLD, quantize=False)` with LRU cap
(`--max-models`, default 4) and idle-time eviction (`--model-idle-time`, default 300 s); eviction is LAZY on
access (no background thread — pocket-tts is not thread-safe); eviction MUST `del` the model object + release
memory (no lingering refs), MUST NOT free a model with an in-flight generation (coordinated with the per-model
`asyncio.Lock`, G7), and be guarded by a cache-level lock so two concurrent `get(code)` never double-load;
multilingual models include 24-layer variants (`french_24l`/`german_24l`/`spanish_24l`) materially larger than
English — `max_models=4` can OOM, recommend `--max-models 2` for en+fr workloads (documented README/T23). `get(code)`
lazy-loads via `TTSModel.load_model(language=language_to_model[code], temp=…, lsd_decode_steps=…, noise_clamp=…,
eos_threshold=…, quantize=…)` (D14; in `asyncio.to_thread` for pipecat);
unknown/invalid code SHALL keep the PREVIOUS active language + ERROR log, never raise. `get(code)`
wraps `load_model` in `try/except (FileNotFoundError, ValueError, RuntimeError, OSError, NotImplementedError)` →
ERROR with reason + raises a clear typed `ModelLoadError` the caller maps to keep-previous-language (G11); never a
raw traceback (`ValueError` = `language="french"` at `tts_model.py:298`; `NotImplementedError` = `quantize=True` on CUDA).

**Acceptance criteria:**
- [a] `cache.get('en')` then `cache.get('fr')` then `cache.get('en')` → `load_model` called exactly twice (EN loaded once).
- [b] exceeding `max_models=2` evicts the LRU entry (assert load count).
- [c] `cache.get('zz')` → returns a previous-language sentinel (does NOT raise) + logs ERROR, no crash (R14/R17).
- [d] two concurrent `get('fr')` calls → `load_model` called exactly once (cache-level lock, double-load race).
- [e] `load_model` raising `FileNotFoundError`/`ValueError`/`RuntimeError`/`NotImplementedError` (incl.
  `language="french"` → ValueError) → `get()` raises a clear typed `ModelLoadError` with reason (assert type +
  message), never a raw traceback (G11).

**Verification:** `uv run pytest tests/test_models.py -v` — expect 5/5 pass.

**Must-NOT-Have:**
- MUST NOT spawn a background eviction thread (G7).
- MUST NOT load a model from one language for another (R18).

### [ ] T4 — `pocket_tts_stream/state.py` [REQ:R19] [GUARD:G2]
**Requirement (WHEN the program starts, THE SYSTEM SHALL):** maintain a `VoicePackIndex(root)` that `scan()`s
`VOICES_ROOT` and, per `voice_id`, indexes `speaker_<LANG>.wav(.safetensors)` (default) and
`{style}_{LANG}.wav(.safetensors)` for every discovered language; `get(vid, lang, style=None)` → path or None;
`reload()` re-scans. Re-scan on cache-miss in resolution AND on `<|rescan|>`. Also define
`Run(kind, language, state, voice_id, style, text, ms)` with `kind ∈ {audio, pause}` (`language/state=None`
for pauses). Gen params are NOT Run fields (H2).

**Acceptance criteria:**
- [a] `VoicePackIndex(voices_dir).scan()` indexes `bob/speaker_en.wav` and `bob/whisper_fr.wav`.
- [b] `get('bob','en')` → `bob/speaker_en.wav`; `get('bob','fr','whisper')` → `bob/whisper_fr.wav`; `get('bob','de')` → None.
- [c] adding `voices/bob/speaker_en.wav` then `reload()` (or a cache-miss) makes `<|voice:bob|>` resolvable without restart.

**Verification:** `uv run pytest tests/test_voicepacks.py -v` — expect 3/3 pass.

**Must-NOT-Have:**
- MUST NOT use a file-watcher (D9); re-scan is explicit (`reload()` / cache-miss / `<|rescan|>`).
- MUST NOT put generation params on `Run` (H2).

## Dependencies
None (leaf). All other sub-plans depend on T1–T4.
