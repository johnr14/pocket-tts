# AGENTS.md

Operational guidance for AI agents working in this repo. User-facing detail
lives in [`README.md`](README.md); this file is the agent-facing summary.

## What this is

`pocket-tts-stream`: a CPU-first, multilingual TTS streaming toolkit on
kyutai pocket-tts. One pipeline (`preprocessing.pipeline.build_runs`) feeds
two drivers: the Typer CLI (`pocket_tts_stream/cli.py`, entry
`pocket-tts-stream` / `generate_stream_v2.py`) and the pipecat
`PocketTTSService` (`pocket_tts_stream/server.py`).

## Commands

```bash
uv sync                        # canonical install; pins torch to the CPU index
uv sync --extra postproc       # + pyloudnorm (loudness offline stage)
uv sync --extra eval           # + jiwer + faster-whisper (WER/CER eval harness)
uv run pytest tests/ -q        # full suite
uv run pytest tests/test_cli.py -q
uv run ruff check . && uv run ruff format --check .
uv run pocket-tts-stream --help   # never loads a model or touches the network
```

## Where to look

| Area | File |
|---|---|
| CLI flags, presets, guards | `pocket_tts_stream/cli.py` |
| DSP stage chain + offline registry | `pocket_tts_stream/postproc.py` |
| Stereo WAV writer + interleaved PCM | `pocket_tts_stream/stereo_wav.py` |
| pipecat realtime DSP processor | `pocket_tts_stream/pipecat_postproc.py` |
| pipecat TTSService | `pocket_tts_stream/server.py` |
| Run construction (single source of truth) | `preprocessing/pipeline.py` |
| Flag-surface tests | `tests/test_cli.py` (T3/T5 blocks), `tests/test_pipecat_service.py` (T6 block) |
| Eval CLI entry (`pocket-tts-eval`) | `pocket_tts_stream/eval_cli.py` (flags, exit codes, warn-and-skip gate) |
| Eval harness modules | `pocket_tts_stream/eval_harness/` (`corpus.py` reference passages, `metrics.py` Score/S-D-I, `transcribers.py` faster-whisper backend, `synthesize.py` sample→WAV, `runner.py` console UX + `.log`) |
| Eval tests | `tests/test_eval_*.py` (packaging, corpus, metrics, transcribers, synthesize, runner, cli) |

## Postproc flag surface (branch `feat/postproc`)

DSP stages are tri-state paired flags (`--pp-x` / `--no-pp-x`; unset keeps
the preset's value): `--pp-dcblock`, `--pp-hpf`, `--pp-level`, `--pp-clip`,
`--pp-limit`. Neural offline stage: `--pp-deepfilter` (DeepFilterNet denoise).
Channels: `--channels mono|stereo` (mono default; stereo implied by the
preset), `--stereo-mode dual|haas`. Preset: `--best-fast` (DSP + stereo, no
offline; the former `--best-deepfilternet` preset was dropped — negligible
audible effect on clean TTS — leaving `--pp-deepfilter` as the offline
opt-in).

Hard constraints agents must not break:

- **Default is byte-identical.** No postproc flag and no preset means no
  postproc plan at all; the output must match a pre-postproc build exactly.
- **Offline / neural stages are WAV-only.** `--pp-deepfilter` with
  `--pcm-out` or `--parallel` exits 2.
- **Missing optional deps warn-and-skip**: exit 0, output identical to the
  same run without the stage.
- **pipecat path is mono-only and realtime-safe.** `TtsDspProcessor` refuses
  non-mono frames with an upstream `ErrorFrame` and never runs offline
  stages; `from_preset("best")` warn-and-skips them.

## Eval harness surface (branch `feat/eval`)

`pocket-tts-eval <sample-file|sample-dir>` scores voice-clone
intelligibility: per sample it synthesizes the reference passage through the
same `build_runs` pipeline, transcribes with faster-whisper (CPU int8), and
reports WER/CER + S/D-I error taxonomy. Optional `eval` extra
(`uv sync --extra eval`): `jiwer>=4,<5`, `faster-whisper` (unversioned
floor per postproc convention; no CPU-index pin, it does not use torch),
and `pyyaml` (sidecar YAML only). User-facing detail lives in the README
"Voice-clone eval" section.

Resume (branch `feat/eval-resume`): default-on. Every `.log` carries
`fingerprint:` + `source_sha256:` headers (immediately after `seed:`); a
sample skips iff `not --force` and its planned log or sidecar `qa` matches
the current fingerprint and input-bytes hash. Skipped samples emit
`skipped (cached): <name>` on stderr and re-render their stdout block from
the cached log (byte-identical when logs are present; a yaml-only hit emits
a reduced block instead). Yaml-bearing samples keep their generated audio
next to the input as `<stem>-pocket_tts.wav` and get a `qa` block merged
into the existing sidecar (`pocket_tts_stream/eval_harness/yaml_sidecar.py`).
Progress display (branch `feat/eval-progress-ux`): a tqdm bar plus
`eval plan:` (pre-run: to-run / full-cached / partial-cached /
rating-skipped + per-level cached-vs-missing lines) and `eval summary:`
(post-run: fresh-only timing averages) print on stderr at ALL validation
levels including 0; stdout stays results-only.

High validation + rating gate (branch `feat/eval-high-validation`):
`--high-validation 0|1|2` (default 0 = off; 1 re-validates main PASS/REVIEW
samples on the Clara passage, 2 adds the hard-stress Theo passage; levels
1+ refuse a non-EN `--language` with exit 2) and `--min-rating [N]`
(absent = off; bare = 6; integer 0-10; processes only samples whose sidecar
`user_rating >= N`, skips unrated/below-gate with
`skipped (rating): <name>` on stderr and no writes). Worst-wins result
model: final verdict = worst tier FAIL > WARN > REVIEW > PASS across main +
validation records; the table's WER/CER show the worst values with a `*`
marker when they differ from main; stdout ends with `validation L1:/L2:`
lines + `overall verdict:`; the `.log` gains `validation:` sections plus
`overall_wer:`/`overall_cer:`/`overall_verdict:` headers; the sidecar `qa`
gains a `validation` list + `overall_wer`/`overall_cer` (metrics stays
main-only; `user_rating` still keys off main WER, downgrade-only). The fingerprint
schema is v4: the main fingerprint (`fp_main`, the `.log`'s
`fingerprint:` / top-level `qa.eval_fingerprint`) covers the reference passage,
`--language`, `--model-size`, the transcriber, the seed, and the `--best-fast`
DSP setting (validation level and passage texts moved out at v3), and
each validation record + sidecar `qa.validation[]` entry carries its own
per-passage fingerprint; `min_rating` and `--print-chunks` deliberately not
fingerprinted (selection and display, not scoring).
The v1->v2, v2->v3, and v3->v4 bumps each made pre-bump caches re-process
exactly once by design.

Eval synthesis flags: `--best-fast` (default off) applies the full DSP chain
(DC block → high-pass → leveling → soft clip → limiter, all on; mono only,
never the CLI's stereo upmix) to every synthesis of the run — main,
validation, and confirm re-syntheses share one audio condition — and enters
the fingerprint (v4 `postproc` axis), so toggling it re-processes every
sample exactly once. `--print-chunks` (default off) prepends each freshly
synthesized sample's synthesis runs (CLI `run:`/`pause:` format, main passage
only) to its stdout block; display-only, never fingerprinted or logged, so
cached hits print nothing.

Hard constraints agents must not break:

- **Level 0 is byte-identical (stdout/log/sidecar).** `--high-validation
  0` (the default) produces stdout, `.log`, and sidecar bytes identical
  to the pre-validation build, except the
  `fingerprint:`/`eval_fingerprint` values changed with the v1->v2, v2->v3, and
  v3->v4 schema bumps (the intended one-time cache invalidation). No
  validation sections, no `overall_*` headers, no `*` marker, no
  `qa.validation` trio. Stderr carve-out: the tqdm progress bar and the
  `eval plan:`/`eval summary:` summaries print on stderr at ALL levels
  including 0; stdout stays results-only. Flag carve-outs: `--best-fast`
  changes the audio (and therefore scores/fingerprint) by design;
  `--print-chunks` prepends CLI-format run lines to freshly synthesized
  samples' stdout blocks only (cached hits print nothing).
- **No sidecar creation.** The rating gate and validation merge never
  create a sidecar; writes stay update-if-exists.
- **No `qa`/verdict/token key renames.** The `qa` schema (key names, token
  strings, `thresholds` string) is an external contract; the
  `validation`/`overall_wer`/`overall_cer` trio is additive and appended
  after `thresholds`. `qa.metrics` stays main-only and `user_rating` stays
  main-WER downgrade-only (a validation FAIL never downgrades it).
- **Rating-skip semantics (`--min-rating`).** The `--min-rating` gate runs
  before the resume check, in sample order; unrated (no sidecar, absent or
  non-int rating) = skip; `--force` never lifts it; skipped samples produce
  no stdout block, no table row, and no file writes.
- **Passage identities are a cross-file contract.** `("clara",
  "hard-stress")` names the corpus constants, the `.log`'s `validation:`
  sections, the stdout `validation L1:/L2:` lines, and the sidecar
  `qa.validation` entries; all four must use the same ids.
- **faster-whisper is the only implemented transcriber.** The `Transcriber`
  protocol (`transcribe(audio: Path, language: str | None) -> Transcript`)
  and the one-entry registry are shaped so the documented Nvidia futures
  (`nemotron-3.5-asr-streaming-0.6b` via `AutoModelForRNNT`,
  `parakeet-tdt-0.6b-v3` via `AutoModelForTDT`) fit later as new registry
  entries; no Nvidia/NeMo/transformers code exists now and none should be
  added without a new plan.
- **Warn-and-skip, offline `--help`.** `ensure_eval_deps()` probes `jiwer`
  then `faster_whisper` with real imports; a missing or broken extra prints
  a loud stderr warning and exits 0 with nothing on stdout (the whole
  deliverable is skipped, so scripts must check stdout). The CLI module top
  pulls typer + stdlib + stdlib-only corpus constants only, so `--help`
  never loads a model or touches the network.
- **Base install stays byte-identical.** The eval extra adds no base
  dependency (uv.lock gates jiwer/faster-whisper/pyyaml to `extra == 'eval'`),
  the `pocket-tts-eval` script entry is always registered but inert without
  the extra, and eval runs must not change existing `pocket-tts-stream`
  flags, defaults, or output bytes.
- **Resume is default-on; `--force` is the only escape.** No `--no-resume`
  alias. Skip decisions are computed up front in sample order before any
  synthesis; a corrupt/old-format/stale log or sidecar is a miss that
  re-processes, never a crash.
- **Incremental per-passage resume.** Validation state is decided per
  passage: a cached main never re-synthesizes; only missing/stale
  passages drain (an L0-cached sample at L2 synthesizes both passages
  and nothing else; an L2 log read at L1 promotes to a full hit).
  Sidecar-source rescue (matching sidecar + absent log): a WARN/FAIL
  main resumes as the reduced yaml-only hit at level >= 1; a PASS/REVIEW
  main hydrates the main + fresh entries and synthesizes only the
  missing passages, with `confirm: cached` on stdout and
  `transcript-not-cached (sidecar rescue)` notes in the re-written log;
  PASS/REVIEW + all-entries-fresh + log-absent stays a conservative full
  re-process (the reduced block cannot carry worst-wins rows).
  `--force` bypasses everything.
- **`_collect_samples` excludes reserved derived names.**
  `*-pocket_tts.wav` and `*.confirm-seed*.wav` are never collected as voice
  samples, so folder re-runs never evaluate the eval's own outputs. The
  `-pocket_tts` / `.confirm-seed` naming is a reserved convention.
- **Sidecars are update-if-exists, never created.** The eval writes a `qa`
  block only into a sidecar that already exists next to the input; absent
  sidecar means no write. The `qa` schema (key names, token strings,
  `thresholds` string) is an external contract with the consumer toolchain;
  do not rename keys or tokens.
- **Sidecar inscription is per-sample and self-healing.** Each completed
  sample's `qa` block is inscribed before the next sample starts
  synthesizing (interrupt-safe); a log-hit skip backfills a sidecar whose
  `qa` is absent/stale from the parsed log (current fingerprint → no
  rewrite; corrupt sidecar → left alone); planning emits
  `sidecar: none for <name> (qa results not inscribed)` on stderr for every
  sidecar-less sample.
- **YAML step warn-and-skips independently.** A missing pyyaml at merge
  time (or a corrupt/unreadable sidecar) prints one loud stderr warning and
  skips only the YAML step; the eval continues and exits 0.
- **`EVAL_FINGERPRINT_VERSION` bump policy.** The fingerprint does not pin
  unversioned deps (pocket-tts, faster-whisper). Any behavior drift that
  changes results for identical inputs, including an unversioned-dep
   update, requires a manual `EVAL_FINGERPRINT_VERSION` bump in
   `runner.py` (currently `4`) so all caches self-invalidate exactly once.

## Conventions

- Tests: `uv run pytest tests/ -q` must be green before committing. A
  pre-existing red test is fixed or explicitly skipped with
  `pytest.mark.skip(reason="Pre-existing: ...")`; never leave a red test
  unexplained and never delete a failing test to get green.
- Do not assert natural-language help prose; assert flag registration and
  exit codes (see `tests/test_cli.py` t3_a for the pattern; pin `COLUMNS=200`
  via monkeypatch so rich does not ellipsize labels).
- `deepfilternet` (PyPI 0.5.6, latest) carries stale metadata: `numpy<2.0`
  (defeated by the `[tool.uv] override-dependencies` entry — pocket-tts
  needs numpy>=2 and the Rust libdf wheel works under numpy 2) and it
  undeclares torchaudio, which `df.io` imports at module level (the extra
  declares it, pinned to the CPU index). On torchaudio>=2.9 the removed
  `torchaudio.backend` package breaks `import df`; `postproc.py` installs an
  idempotent, version-gated `torchaudio.backend.common` stub (AudioMetaData
  namedtuple — only used for file annotations `load_audio` never calls) at
  module import and again inside `deepfilter_run`, so the stage runs for
  real. The runtime probes in `tests/test_cli.py` (T5) and
  `tests/test_offline.py` now run unskipped in this env; they still
  skip-release on a genuinely broken install. `deepfilter_run` is strictly length-preserving: DF's 480-sample
  (10 ms @48k) algorithmic delay is compensated by the package's `pad=True`.
- Branch discipline: feature work happens on feature branches; never push to
  `main` unless asked.
