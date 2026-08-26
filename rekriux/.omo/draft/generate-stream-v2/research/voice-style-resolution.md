# Research: `<|voice:NAME|>` / `<|style:NAME|>` / `<|lang:CODE|>` marker resolution (voicepack model)

## Voicepack convention (user-specified)
Under `VOICES_ROOT` (`--voices-dir` / env `POCKET_TTS_VOICES_DIR`):
```
<voice_id>/
  speaker_<LANG>.wav        # default voice for LANG (speaker_en.wav, speaker_fr.wav, ...)
  <style>_<LANG>.wav        # style variant (whisper_fr.wav, angry_en.wav, ...)
```
`LANG` = short code (`en`, `fr`, `de`, `es`, `it`, `pt`). Predefined HF voices (`alba`, …) and explicit
paths / `hf://` URLs also work (pass-through to `get_state_for_audio_prompt`); for those there is no
local dir, so `<|style|>` is a no-op (warn) unless a matching voicepack dir exists.

## Resolution algorithm (consumed by `preprocessing/voice_style.py`)
Track `active_language` (from `<|lang|>` or default), `current_voice_id`, `active_state`.

- **`<|voice:NAME|>`**: in order —
  1. if `NAME` is a known voicepack id in `VoicePackIndex` for the active language → load
     `VOICES_ROOT/<NAME>/speaker_<LANG>.wav` via `model_cache.get(active_language).get_state_for_audio_prompt(...)`.
  2. else if `NAME` is a predefined HF voice / path / `hf://` URL → `get_state_for_audio_prompt(NAME)`
     (pass-through; no local dir → styles no-op).
  3. else → warn + use DEFAULT voice (D7).
  Set `current_voice_id = NAME`; reset style to none.
- **`<|style:NAME|>`**: if `current_voice_id` in index and `<NAME>_<LANG>.wav` exists → load under
  `model_cache.get(active_language)`; else fallback to `speaker_<LANG>.wav` (base of current voice);
  else DEFAULT voice. Warn on fallback (user: "when a style is un-available, just use
  `speaker_<LANG>.wav`").
- **`<|lang:CODE|>`**: `L' = language_to_model(CODE)`; **re-derive `current_voice_id` under `L'`**
  (index `vid/speaker_<L'>.wav` under `model_cache.get(L')`, or DEFAULT if unavailable); reset style.
  This guarantees the active state is always produced by the active language's model (prevents the
  R18 violation where a bare `<|lang|>` would pair an old-language state with the new model).
- **`<|rescan|>`**: `voicepack_index.reload()` (re-scan `VOICES_ROOT`). No audio emitted.
- **`\n`**: if style active → revert `active_state` to `vid/speaker_<LANG>.wav` (base of current voice,
  or DEFAULT). Voice (`current_voice_id`) persists (D5).

## Caching (R8, language-safe sidecars)
- Voice-state LRU keyed by `(language, profile_path)`, maxsize ≥ 16.
- For local `.wav`/`.mp3` sources, export a `.safetensors` sidecar with the SAME stem+lang
  (`speaker_fr.wav` → `speaker_fr.safetensors`). Because the filename includes `LANG`, the sidecar is
  naturally per-language and is NEVER reused across languages — this resolves the spec-review finding
  that a path-only sidecar would let an FR-derived state be silently reused for EN.
- Predefined/path/URL voices: in-memory LRU only (no on-disk sidecar).

## VoicePackIndex (R19)
- `scan()` walks `VOICES_ROOT`; for each subdir `vid/`, globs `*.wav`/`*.safetensors`; matches
  `speaker_(?P<lang>\w+)` → `index[vid][lang].speaker`; `(?P<style>\w+)_(?P<lang>\w+)` →
  `index[vid][lang].styles[style]`.
- Re-scan on launch, on cache-miss (so dropping a new pack + referencing it works without restart),
  and on `<|rescan|>`. A full file-watcher (watchdog) is NOT required; cache-miss + `<|rescan|>` cover
  "on folder change" with no extra dependency.
