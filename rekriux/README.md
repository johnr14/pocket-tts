# pocket-tts-stream

A standalone, **CPU-first, multilingual TTS streaming toolkit** built on
[kyutai **pocket-tts**](https://huggingface.co/kyutai/pocket-tts) (unpinned —
tracks the latest release).

One user text — rich with inline markers — becomes an ordered list of
synthesis **runs** (one per voice / language / style segment, with silence
pauses between them), and the resulting audio is streamed out. There are two
ways to drive the *same* pipeline:

- a **CLI** — `pocket-tts-stream` (or `generate_stream_v2.py`) — for scripts
  and for piping raw int16 PCM to a device;
- a **pipecat `TTSService`** — `pocket_tts_stream.server.PocketTTSService` —
  for realtime pipelines.

Both call the **same** `preprocessing.build_runs` function: the single source
of truth for marker / voice / style / pause handling (the T25 test asserts
they share one object). Nothing here imports a model at import time — models
are loaded on demand through a shared cache.

## Install

This is a [uv](https://docs.astral.sh/uv/) project. From the repo root:

```bash
uv sync          # creates .venv, installs deps, pins torch to the CPU wheel index
```

`uv sync` is the canonical install: it resolves `torch` from the CPU-only
wheel index (`[tool.uv.sources]`). A plain `pip install -r requirements.txt`
works for the other deps but pulls `torch` from PyPI's default (GPU) index,
so prefer `uv sync`.

`requirements.txt` mirrors `pyproject.toml`'s runtime deps
(`pocket-tts`, `emoji`, `pipecat-ai`, `torch`) for reference.

## Quick start (CLI)

```bash
# Write a 24 kHz mono WAV (first run downloads the ~1 GB model from the HF hub):
uv run pocket-tts-stream "Hello, world" -o out.wav -l en

# Use a local voice pack and a style, in French:
uv run pocket-tts-stream "<|lang:fr|><|voice:alba|><|style:whisper|>Bonjour" \
    -o out.wav --voices-dir ./voices

# Pipe raw int16 PCM to stdout (no WAV header) for a device / aplayer:
uv run pocket-tts-stream "Hello" --pcm-out

# Read the text from a file instead of the argument:
uv run pocket-tts-stream --text-file input.txt -o out.wav
```

The text argument defaults to `-` (stdin). `--help` never loads a model or
touches the network.

The CLI is a single flattened command — `pocket-tts-stream <text> [options]`
— with no `generate` subcommand. The repo-root shim
`python generate_stream_v2.py` has the same shape.

### CLI flags

| Flag | Meaning |
|---|---|
| `text` (positional, `-`) | text to speak, or `-` for stdin (use `--text-file` for a file) |
| `-o, --output` | output WAV file |
| `--pcm-out` | stream raw int16 PCM (no WAV header) to stdout instead |
| `-v, --voice` | starting voice (voice-pack id / predefined / `hf://` / path) |
| `--style` | starting style variant |
| `-l, --language` | starting language (short code or full name) |
| `--text-file` | read the text from this file |
| `--mode` | chunk mode: `paragraph` (default) or `sentence` |
| `--max-chars` | max characters per chunk (default `120`; an overlong sentence splits at clause boundaries `; : ,` and spaced dashes, never inside a marker or between two digits) |
| `--expand-contractions` | enable contraction/acronym expansion |
| `--emoji-mode` | emoji policy: `strip` / `describe` (default) / `keep` |
| `--no-normalize` | disable text normalization |
| `--voices-dir` | voice-pack root (default `$POCKET_TTS_VOICES_DIR` or `./voices`) |
| `--model-idle-time` | evict a language's model after N s idle (default `300`) |
| `--max-models` | max languages kept loaded at once (default `4`) |
| `--sampler-decode-steps`, `--temperature`, `--noise-clamp`, `--eos-threshold` | generation parameters (pocket-tts) |
| `--frames-after-eos`, `--max-tokens` | EOS padding / token budget (pocket-tts) |
| `--quantize` | int8-quantize the flow LM (CPU-only — see caveats below) |
| `--seed` | seed the RNG once at startup for reproducibility |
| `-q, --quiet`, `--print-chunks`, `--dry` | verbosity / introspection |
| `--no-ellipsis-pause` | keep `…`/`..` literal instead of mapping to `<\|pause\|>` (the mapping is on by default) |
| `--subtitles` | also write `.srt`/`.vtt` next to the WAV: `off` (default), `srt`, `vtt`, or `both` (WAV mode only) |
| `--subtitle-cues` | cue granularity for `--subtitles`: `chunk` = one cue per audio run, id = run index (default); `continuous` = one cue spanning the audio |
| `--pp-dcblock` / `--no-pp-dcblock` | postproc DC-blocker stage; unset keeps the preset's value (off unless a `--pp-*` flag or preset enables postproc) |
| `--pp-hpf` / `--no-pp-hpf` | postproc 60-80 Hz high-pass stage; unset keeps the preset's value |
| `--pp-level` / `--no-pp-level` | postproc slew-limited RMS leveling stage; unset keeps the preset's value |
| `--pp-clip` / `--no-pp-clip` | postproc tanh soft-clip stage; unset keeps the preset's value |
| `--pp-limit` / `--no-pp-limit` | postproc peak-limiter stage; unset keeps the preset's value |
| `--pp-deepfilter` | neural offline stage: DeepFilterNet denoise per run (WAV-only; needs the `deepfilternet` package, else warned and skipped) |
| `--channels mono\|stereo` | output channels: mono (default) or stereo 2ch L/R (stereo is also implied by `--best-fast`) |
| `--stereo-mode dual\|haas` | stereo upmix: `dual` (dual-mono) or `haas` (widened right) |
| `--best-fast` | fast preset: every DSP stage + stereo, no offline stages (the former `--best-deepfilternet` preset was dropped — its extra offline stages had negligible audible effect on clean TTS; use `--pp-deepfilter` to opt in explicitly) |

**Postproc constraints.** With no postproc flag and no preset the output is
byte-identical to a pre-postproc build. The offline / neural stages buffer a
whole run and may load models, so they are **WAV-only**: `--pp-deepfilter`
combined with `--pcm-out` or `--parallel` is refused with
exit 2. A missing optional dependency is warned-and-skipped (exit 0, output
identical to the same run without the stage). The DSP stages need
`pyloudnorm` for the loudness baseline and the neural stage needs
`deepfilternet` (`uv sync --extra postproc`; DeepFilterNet denoises at its
native 48 kHz full-band rate, resampling to/from the 24 kHz pipeline inside
the stage). deepfilternet 0.5.6 carries stale metadata: its `df.io` imports
`torchaudio.backend.common`, a package torchaudio>=2.9 removed — postproc
installs a minimal `torchaudio.backend` stub at import time (idempotent,
version-gated) so the stage runs on current torchaudio builds; the same
warn-and-skip applies if the package is missing or broken in any other way.
The old `--best` flag was renamed to `--best-deepfilternet` when
the neural stage switched from Resemble Enhance to DeepFilterNet; that
preset was later dropped (negligible audible effect on clean TTS), leaving
`--best-fast` as the only preset and `--pp-deepfilter` as the offline opt-in.

## Voice-clone eval (pocket-tts-eval)

`pocket-tts-eval` rates voice-clone samples for intelligibility. Point it at
one voice-sample file or a folder of them; per sample it synthesizes a long
pitfall-rich reference passage with pocket-tts (the sample is the voice
reference), transcribes the result back with faster-whisper (CPU, local), and
reports WER/CER plus a word-level error breakdown: substitutions
(mispronounced), deletions (missing), and insertions (extra). Whole dropped
sentences, stutter repeats, and navigation-keyword misses are detected
separately and feed the verdict. Diagnostic phrases (`turn left`, `rural`,
`Worcestershire`, `flour`, `bouquet`, `sixth`) are probed for recall against
the transcript. Recall is count-based: a phrase occurring twice in the
passage (the `turn left` immediate-repeat trap) needs two occurrences in the
transcript, so a dropped repeat scores MISS. Every sample also gets a
`<sample>.log` file, and the generated WAV is kept under `<outdir>/audio/`.
Folder runs end with a ranked best-to-worst table. The shorter French
alternate passage is untouched by the probe swap: it never contained
`flower`.

The extra is optional and off by default:

```bash
uv sync --extra eval   # + jiwer (WER/CER) and faster-whisper (ASR)
```

### Eval flags

| Flag | Meaning |
|---|---|
| `sample` (positional) | voice-sample audio file, or a folder of samples (`.wav`/`.mp3`/`.ogg`/`.flac`, searched recursively, sorted by relative path; outputs mirror the folder tree so same-named files never collide) |
| `--text-file` | reference passage file (overrides the default passage and the French alternate) |
| `--language` | pocket-tts language for synthesis (default `english_2026-04_24l`; a French-resolving name auto-selects the shorter FR alternate passage unless `--text-file` is given) |
| `--model-size` | Whisper model size (default `small`; the first transcription downloads it) |
| `--outdir` | output folder, created on demand (default `./eval_out`) |
| `--transcriber` | transcriber backend name (default `faster-whisper`; the only one implemented) |
| `--thread` | `1` runs samples strictly sequentially (default); `2` overlaps synthesis of sample N+1 with transcription of sample N (one lane per stage, same output). Only `1` or `2` are accepted. |
| `--quiet` | stdout carries only the ranking table (single file: only the `score:` line) |
| `--force` | reprocess all samples, ignore cached results |
| `--high-validation 0\|1\|2` | validation level (default `0` = off): `1` re-validates main PASS/REVIEW samples on the Clara passage, `2` adds the hard-stress Theo passage. Levels 1+ are English-only: a non-EN `--language` exits 2 (see the "High validation" section below) |
| `--min-rating [N]` | rating gate: process only samples whose sidecar `user_rating >= N`. Absent = off; a bare `--min-rating` means `6`; `--min-rating N` takes an integer 0-10. Unrated or below-gate samples are skipped with `skipped (rating): <name>` on stderr and nothing is written (see the "The rating gate" section below) |
| `--best-fast` | apply the full DSP postproc chain (DC block → high-pass → leveling → soft clip → limiter, all on; mono only, never the CLI's stereo upmix) to each sample's synthesis. Changes the audio and therefore the scores: it is part of the resume fingerprint, so toggling it re-processes every sample exactly once |
| `--print-chunks` | print each freshly synthesized sample's synthesis runs (CLI `run:`/`pause:` format, main passage only) to stdout before its result block. Display only: never fingerprinted, never logged, so cached hits print nothing |

```bash
# A folder of voice candidates, ranked best to worst:
uv run pocket-tts-eval ./my-voices

# One sample, smaller/faster Whisper model, table-only output:
uv run pocket-tts-eval alba.wav --model-size base --quiet

# Your own reference passage instead of the built-in one:
uv run pocket-tts-eval ./my-voices --text-file my_passage.txt
```

### Example console output

Illustrative example output, not a measurement: values are format examples
chosen to show the output shape, and will differ per sample and machine.

```
=== alba.wav ===
score: WER 4.2% (S1 D0 I1)  CER 1.1%   verdict: PASS
phrase: "turn left" [HIT]  "rural" [HIT]  "Worcestershire" [HIT]  "flour" [HIT]  "bouquet" [HIT]  "sixth" [HIT]
mispronounced (1): "sixth" -> "six"
missing (0):
extra (1): "uh"
dropped (0):
confirm: not-run
log: eval_out/alba.log
=== chipcoach.wav ===
score: WER 14.6% (S11 D2 I3)  CER 6.1%   verdict: WARN
phrase: "turn left" [HIT]  "rural" [MISS]  "Worcestershire" [HIT]  "flour" [HIT]  "bouquet" [HIT]  "sixth" [HIT]
mispronounced (11): "left" -> "light"  "rural" -> "rooral"  "Worcestershire" -> "worcester"  "colonel" -> "kernel"  "sixth" -> "six"  "pharmaceutical" -> "pharmaceutic"  "photosynthesis" -> "photo synthesis"  "electrocardiogram" -> "electro cardio gram"  "bouquet" -> "bookay"  "characteristically" -> "characteristic"  ... +1 more (see log)
missing (2): "calmly"  "truly"
extra (3): "uh"  "and"  "um"
dropped (1): And somehow, I end up in a completely different neighborhood than expected.
confirm: seed 1 clean -> WARN
keywords-missing (1): roundabout
warnings: no_eos 2, skipped_words 1
log: eval_out/chipcoach.log

rank  sample         WER     CER     missed  dropped  verdict
----  -------------  ------  ------  ------  -------  -------
1     alba.wav       4.2%    1.1%    0       0        PASS
2     chipcoach.wav  14.6%   6.1%    2       1        WARN
```

The `dropped (N):` line is always present; `confirm:` follows it (not-run
when nothing was dropped, or the seed-confirm outcome). The
`keywords-missing (N):` and `warnings:` lines appear only when nonzero.

### Verdict tiers

Four tiers, checked FAIL-first:

| Verdict | When |
|---|---|
| `PASS` | none of the conditions below |
| `REVIEW` | WER > 10.0% (`REVIEW_WER_ABOVE`, compared against the raw fraction) or any navigation-keyword miss |
| `WARN` | a dropped sentence that a second seed did not reproduce |
| `FAIL` | WER ≥ 15.0% (`FAIL_WER_ABOVE`, raw fraction) or a drop confirmed at a confirm seed |

Edges: exactly 15.0% is a `FAIL`; exactly 10.0% with no other condition is a
`PASS`. A bad score is still a normal, exit-0 result. Terminal error lists
show at most 10 items, then `... +N more (see log)`.

**Seed confirm.** A whole dropped sentence at seed 0 proves capability, not
consistency, so the runner re-synthesizes the full reference passage at seed
1 (`CONFIRM_SEEDS`) to `<stem>.confirm-seed1.wav` next to the kept WAV (the
seed-0 WAV is never overwritten), re-scores it, and rewrites the `.log` with
the final verdict and confirm detail. Any confirm-seed drop is `FAIL`; all
confirm seeds clean stays `WARN`. If the confirm synthesis itself fails, the
sample stays `WARN` with a `confirm-synthesis-failed` note. A `WARN` verdict
therefore reads: a one-seed drop that a second seed did not reproduce.

**Dispute ladder.** The instrument is fixed at `--model-size small`. To
dispute a drop verdict, re-transcribe the kept seed-0 WAV with
`--model-size large`: a drop that vanishes was ASR-side (the small model
lost the words), one that persists is TTS-side. The canonicalization rules
still apply when re-reading the result, so interpret against canonical
forms, not raw transcript spellings.

**Per-chunk stats are instrumentation.** The `.log`'s `chunks:` section
reports per-run numbers (position, seconds, RMS) so the chunk-position
question can be investigated by hand. Nothing interprets chunk positions
automatically, and no verdict reads them.

### High validation (`--high-validation`)

`--high-validation 0|1|2` re-tests a sample that passed the main passage
against additional fixed passages. Level `0` (the default) runs no
validation at all: the output is byte-identical to a pre-validation build.
Level `1` re-validates samples whose main verdict is `PASS` or `REVIEW` on
the Clara passage; level `2` adds the hard-stress Theo passage. A `WARN` or
`FAIL` main never validates (nothing to add), and validation never triggers
off an already-warned or failed main.

Levels 1+ are English-only: a `--language` that does not resolve to English
combined with `--high-validation 1` or `2` is a usage error (exit 2,
reason on stderr), checked before any sample is processed.

The two passages are fixed corpus constants with the identities `clara` and
`hard-stress` (in level order). Each validation passage is synthesized with
the sample as the voice reference (seed 0, same call shape as the main
pass), transcribed, and scored with the same verdict tiers. A dropped
sentence in a validation passage triggers the same seed-confirm flow per
passage (any confirm-seed drop is `FAIL`, all clean stays `WARN`). An
infrastructure failure on one passage is swallowed into that record: the
empty transcript scores as every reference word missing, so the passage
lands `FAIL` and the worst-wins overlay stays honest.

**Worst-wins verdict.** The sample's final verdict is the worst tier across
the main pass and all validation records, in the order `FAIL > WARN >
REVIEW > PASS`. The ranking table's WER/CER columns show the worst values
across main + extras; when they differ from the main pass's values, the WER
cell carries a `*` worst marker (display only, it never affects ordering).
The stdout block ends with one `validation L1:`/`validation L2:` line per
passage (level order) and a final `overall verdict:` line. The `.log`
gains a `validation:` section per passage (reference, per-passage
fingerprint, WER/CER, verdict, transcript, dropped count, per-passage
confirm detail) plus three
`overall_wer:`/`overall_cer:`/`overall_verdict:` headers carrying the
worst-wins values.

**Fingerprint.** The main fingerprint (the `.log`'s `fingerprint:` line
and the top-level `qa.eval_fingerprint`) covers the main-pass inputs
only: the reference passage, `--language`, `--model-size`, the
transcriber, the seed, and the `--best-fast` DSP setting. The validation level and the validation
passage texts are not part of it; each validation passage carries its
own per-passage fingerprint instead (see "Sidecar `qa` additions"
below). The schema version moved from v1 to v2 when validation landed,
from v2 to v3 with the per-passage split, and from v3 to v4 with the
`--best-fast` postproc axis; each bump self-invalidates
every cached log exactly once (the sample re-runs, then resumes
normally). `--min-rating` is deliberately not fingerprinted (it selects
samples, it does not change scoring), and neither is `--print-chunks`
(display only).

**Reserved names.** Validation WAVs follow the derived-name convention:
`<stem>-pocket_tts.<passage>.wav` next to the kept main WAV, with
per-passage confirms as `<stem>-pocket_tts.<passage>.confirm-seed<N>.wav`.
The `-pocket_tts.` infix is reserved: folder runs never collect these files
as voice samples, so re-running over a folder never evaluates the eval's
own validation outputs.

### The rating gate (`--min-rating`)

`--min-rating` filters folder (and single-file) runs by the consumer
toolchain's 0-10 `user_rating` in the sidecar YAML. Three shapes:

- absent: the gate is off, every sample runs;
- bare `--min-rating`: the gate value defaults to `6`;
- `--min-rating N`: an integer 0-10.

Only samples whose sidecar's top-level `user_rating` is an integer `>= N`
are processed. A sample with no sidecar, an absent rating, or a non-int
rating counts as unrated and is skipped, as is any sample rated below the
gate: one `skipped (rating): <name>` line on stderr, no synthesis, no
transcription, no stdout block, no table row, and no file written (the
`.log`, kept WAV, and sidecar are untouched). The gate runs before the
resume check, in sample order, and `--force` never lifts it. A folder that
filters down to zero samples renders the empty ranking-table shell and
exits 0. The gate value is not part of the fingerprint, so changing it
never invalidates caches.

### Sidecar `qa` additions

At validation level 1+, a fresh `qa` block gains three additive keys after
`thresholds` (the existing key sequence keeps its meaning; this is the same
external contract as the rest of the block):

```yaml
qa:
  validation:         # one entry per validation passage, level order
    - passage: clara
      wer: 0.042      # raw fraction
      cer: 0.011
      eval_verdict: PASS   # the raw tier, REVIEW included
      eval_counts:    # ints, same shape as the top-level eval_counts
        mispronounced: 1
        missing: 0
        extra: 1
        dropped: 0
      eval_fingerprint: <sha256 hex, this passage's fingerprint>
  overall_wer: 0.042  # raw max across main + extras
  overall_cer: 0.011
```

Each entry carries its own per-passage `eval_fingerprint`, hashed over
the main-pass inputs plus the passage id and text. It differs from the
`.log`'s `fingerprint:` line and the top-level `qa.eval_fingerprint`,
which are the main pass's fingerprint, so per-passage history stays
auditable. The merge is current-run-wins: a level-0 re-run
clears stale validation entries (an empty list when nothing validated).
`qa.metrics` stays main-passage-only, and `user_rating` is still keyed off
the main raw WER only: a validation `FAIL` never downgrades the rating on
its own.

### Per-sample .log format

One UTF-8/LF file per sample, summary-first, with stable `key: value`
headers so `grep`/`awk` can parse it. Keys and order:

```
sample: alba.wav
reference: <full reference text, self-contained>
language: english_2026-04_24l
seed: 0
fingerprint: <sha256 hex identifying the run's settings (see Resume)>
source_sha256: <sha256 hex of the input sample file bytes>
audio: eval_out/audio/alba.wav
wer: 4.2% (S1 D0 I1 of N48)
cer: 1.1%
verdict: PASS
synthesis_s: 61.3
transcribe_s: 18.7
warnings_no_eos: 0
warnings_skipped_words: 0
transcript: <full ASR-produced text>
mispronounced:
  - "sixth" -> "six" (ref word 47)
missing:
  - <none>
extra:
  - "uh" (hyp word 12)
phrase_recall:
  - "turn left": HIT
  - "rural": HIT
keyword_recall:
  - "left": HIT
  - "sixth": HIT
dropped_sentences:
  - <none>
stutter:
  - <none>
chunks:
  - run 3: audio, 118 chars, 5.0s, rms 0.21
audio_health:
  - audio_s: 61.300
  - silence_frac: 0.102
  - clip_frac: 0.000
  - peak: 0.812
  - rms: 0.156
confirm:
  - <none>
notes:
```

The `.log` keeps the full error lists with 1-based word indices (the
terminal block omits the indices and truncates at 10). Empty lists render
`  - <none>`; an empty `notes:` renders the bare key. A sample whose
synthesis produced no usable audio gets `notes: synthesis produced no
usable audio` and scores with every reference word missing.
`warnings_no_eos` counts chunks that hit the generation cap without EOS
(chunk-tail truncation risk); `warnings_skipped_words` counts overlong
chunks that may drop words. Both are pocket-tts warnings attributed
per sample — the smoke to the deletion fires.

The sections added for drop forensics:

- `keyword_recall`: the navigation keywords of the default passage
  (`300`, `right`, `street`, `straight`, `two`, `second`, `exit`,
  `roundabout`, `left`, `sixth`, `turn`) checked against the transcript,
  digit forms included (`two` matches `2`, `sixth` matches `6` or `6th`).
  The list is reference-gated: keywords absent from the reference are
  omitted, so a custom `--text-file` passage is not failed on keywords it
  does not contain. A miss on any listed keyword forces at least `REVIEW`.
- `dropped_sentences`: whole sentences missing from the transcript, one
  bullet each with a run attribution: `(run 4, tail, 1.1s, rms 0.02)` when
  the sentence maps to one synthesis run (the position inside the run is
  head / mid / tail), `(runs 3(mid)+4(head))` when the sentence straddles a
  run boundary, `(unmapped)` when attribution fails. Attribution is
  diagnostic only; the verdict does not read it.
- `stutter`: a word repeated three or more times consecutively in the
  transcript where the reference has it exactly once.
- `chunks`: one bullet per synthesis run, `run N: kind, chars, seconds,
  rms` (pauses included, `kind: pause`). Instrumentation for the
  chunk-position question; no interpretation is computed from it.
- `audio_health`: advisory forensics read straight from the kept WAV:
  `audio_s`, `silence_frac`, `clip_frac`, `peak`, `rms`. Advisory only,
  nothing scores them.
- `confirm`: seed-confirm detail, one `seed N: clean` / `seed N: dropped`
  bullet per confirm seed; `  - <none>` when no drop triggered the confirm
  pass.

### stdout vs stderr

stdout carries results only: the per-sample blocks stream as each sample
completes, then (folder mode) one blank line and the ranking table. stderr
carries one liveness line per stage (`synthesizing alba.wav ...`,
`transcribing alba.wav ...`), a final `results in <outdir>` diagnostic, and
all errors. Piping `> results.txt` stays clean; stderr liveness lines run
even with `--quiet`.

**Progress display.** stderr also carries a tqdm progress bar (one `pass`
unit per synthesis or transcription step; it grows when validation
triggers mid-run) plus two run summaries, and all of it prints at every
validation level, including 0. The bar needs the `eval` extra's tqdm;
without it (or with a broken install) the run is identical minus the bar.
Right after planning, a pre-run plan summary; after the ranking table, a
post-run summary. Illustrative stderr transcript (values are format
examples, not a measurement):

```
eval plan: 3 samples: 1 to-run, 1 full-cached, 1 partial-cached
validation L1: clara — 1 cached, 1 to-run
validation L2: hard-stress — 0 cached, 2 to-run
skipped (cached): alba.wav
synthesizing bea.wav ...
transcribing bea.wav ...
 25%|###       | 1/4 [00:20<01:00, 20.0s/pass]
eval summary: 3 samples: 1 processed, 1 cached, 1 partial
main: avg synthesis 61.300s, avg transcribe 18.700s (n=1)
validation L1: clara — avg synthesis 58.200s, avg transcribe 17.900s (n=1)
results in eval_out
```

The `eval plan:` line counts to-run / full-cached / partial-cached
samples (plus `N rating-skipped` whenever `--min-rating` is set, even at
0), then one `validation L<i>: <passage> — N cached, M to-run` line per
required passage at level 1+. Per level, fresh mains count as to-run (an
upper bound: whether a fresh main validates is decided by its verdict at
run time), a partial counts in the passage it is missing, and a WARN/FAIL
main's full hit counts in neither bucket. The `eval summary:` averages
cover fresh work only: cached samples and a partial's hydrated records
are excluded, and per-passage lines print only for passages with at
least one fresh timing. The bar and summaries run even with `--quiet`
(stdout stays table-only).

### Resume

Resume is on by default. On a repeat run over the same samples, each sample
whose cached result still validates is skipped: no synthesis, no
transcription, no confirm pass, and the `.log` and kept WAV are untouched.
Each skipped sample prints one stderr line, `skipped (cached): <name>`, and
its normal stdout block is re-rendered from the cached log, so stdout stays
byte-identical to a fresh run when the logs are present. `--force` is the
escape hatch: it reprocesses everything and re-inscribes sidecars.

A cached result is stale (the sample re-runs) when any fingerprint input
changed: the reference passage, `--language`, `--model-size`, the
transcriber, or the `--best-fast` DSP setting; a bump of the internal `EVAL_FINGERPRINT_VERSION`; or a
change to the input audio's bytes. Changing the `--high-validation` level
or a validation passage does not invalidate the main fingerprint; it
drives the per-passage resume check instead (see below). Logs from
before this feature (no
`fingerprint:`/`source_sha256:` headers) count as stale too, so an old
`eval_out/` re-runs exactly once and then resumes normally. A corrupt or
half-written log is also just a miss: the sample re-runs, nothing crashes.

**Validation resume, per passage.** At level 1+, a main-pass cache hit
does not imply a validation-pass hit, and validation state is decided
per passage. A sample whose main verdict was `PASS` or `REVIEW` skips
only the passages whose cached `validation:` sections carry a fresh
per-passage fingerprint; the missing or stale passages re-synthesize
while the cached main pass and the fresh passages are never re-done. So
an L0-cached sample re-run at level 2 synthesizes both validation
passages and nothing else, and an L2 log read back at level 1 promotes
to a full hit (clara is a prefix of the required passages). A `WARN` or
`FAIL` main never validated, so its main hit alone resumes at any
level. `--force` bypasses all of it and re-synthesizes everything.

**Sidecar-source rescue.** When the `.log` is absent or invalid but the
sidecar `qa` block matches the current run, the sample can still resume
from the sidecar:

- A `WARN` or `FAIL` main (nothing ever validated) resumes as the
  reduced yaml-only hit at any level, level 1+ included.
- A `PASS` or `REVIEW` main with sidecar validation entries hydrates the
  main pass and every fresh entry, then synthesizes only the missing
  passages. The re-written log marks each hydrated record with a
  `transcript-not-cached (sidecar rescue)` note (the sidecar carries no
  per-passage transcripts) and the stdout block renders `confirm: cached`
  instead of confirm detail.
- A `PASS` or `REVIEW` main whose sidecar entries are all fresh but
  whose log is absent still re-processes fully, by design: the reduced
  block cannot carry the worst-wins rows a validated sample needs.

Two output deviations on resumed runs, both by design:

- When a sample's sidecar YAML validates but its `.log` is absent or
  invalid, the stdout block is a reduced form (`=== name ===`, the `score:`
  line, a count-only `dropped (N):`, `confirm: cached`, and the planned
  `log:` path). This case is explicitly not byte-identical to a fresh run;
  the logs-present case is.
- Resumed ranking rows sort on 1-decimal rounded WER/CER percents (what the
  log stores) while fresh rows sort on raw fractions, so near-tie order can
  differ from a fresh run.

### Sidecar YAML

When a voice sample already has a sidecar `<stem>.yaml` next to it, the eval
inscribes a `qa` block into it after a fresh run. The eval never creates a
sidecar: no sidecar, no write. The merge refreshes only the known `qa` keys;
unknown top-level keys and unknown `qa` sub-keys are preserved verbatim.

Inscription happens per sample, immediately after that sample completes, so
an interrupted folder run keeps the `qa` blocks of every sample that
finished. A sample that skips via its cached log also heals a sidecar whose
`qa` block is missing or stale (rebuilt from the log; a sidecar whose
fingerprint is already current is never rewritten, and a corrupt sidecar is
left as-is), and every sample without a sidecar announces
`sidecar: none for <name> (qa results not inscribed)` on stderr during
planning.

A yaml-bearing sample keeps its generated audio next to the input as
`<stem>-pocket_tts.wav` (confirm seeds as
`<stem>-pocket_tts.confirm-seed<N>.wav` alongside), and the `.log`'s
`audio:` header points there; no `<outdir>/audio/` copy is kept for those
samples. Samples without a sidecar keep the `<outdir>/audio/` layout. The
names `-pocket_tts` and `.confirm-seed` are reserved: folder runs never
collect `*-pocket_tts.wav` or `*.confirm-seed*.wav` files as voice samples,
so re-running over a folder never evaluates the eval's own outputs. At
validation level 1+ the per-passage WAVs
(`<stem>-pocket_tts.<passage>.wav` and their confirms) follow the same
reserved-name rule and are never collected either. Derived files are
overwrite-only and never deleted; stale confirm WAVs from a removed confirm
seed linger.

The `qa` block shape (this is an external contract shared with the consumer
toolchain; key and token names are stable):

```yaml
qa:
  metrics:            # raw fractions, floats
    wer: 0.146
    cer: 0.061
  asr:
    model: faster-whisper:small
    transcript: <full ASR-produced text>
    language: english_2026-04_24l
    audio: <path to the -pocket_tts.wav>
  eval_verdict: WARN  # the raw tier, REVIEW included
  verdict: WARN       # plain tier only: PASS / WARN / FAIL, never a token
  warn_tokens: []     # causes, fixed order:
                      # eval-keyword-miss, eval-wer-review, eval-drop-warn
  fail_tokens: []     # causes, fixed order:
                      # eval-wer-fail, eval-drop-confirmed
  eval_counts:        # ints
    mispronounced: 11
    missing: 2
    extra: 3
    dropped: 1
  source_sha256: <sha256 hex of the input sample file bytes>
  eval_fingerprint: <sha256 hex, same value as the .log's fingerprint:>
  notes: <confirm outcome + warnings, mirrors the .log's notes>
  analyzed_at: 2026-09-13T12:00:00+00:00
  thresholds: eval-tiers:REVIEW_WER_ABOVE=0.10,FAIL_WER_ABOVE=0.15
  validation: []      # level 1+: one entry per validation passage (see
                      # "Sidecar qa additions"); [] when nothing validated
  overall_wer: 0.146  # raw max across main + extras (== metrics.wer at level 0)
  overall_cer: 0.061
```

`qa.verdict` holds the plain mapped tier only. A `FAIL` keeps the tier with
its causes in `fail_tokens` (`eval-wer-fail` for the WER band,
`eval-drop-confirmed` for a confirmed drop, both in that order when both
hold). A `REVIEW` maps down to `WARN` with its firing causes in
`warn_tokens`, filtered in the fixed order `eval-keyword-miss`,
`eval-wer-review`, `eval-drop-warn` (keyword-miss REVIEW at low WER,
WER-driven REVIEW, unconfirmed-drop WARN). No firing cause means an empty
list, never `null`.

The machine also writes `user_rating` (the consumer toolchain's 0-10 human
curation score), downgrade-only, keyed off the raw WER: `WER >= 0.15`
writes `0`, `0.10 < WER < 0.15` writes `4`, and `WER <= 0.10` leaves the
rating untouched. An absent rating gets the machine value; an existing int
rating is only lowered, never raised (human curation wins ties and up); a
non-int rating is left untouched with a note. The `4` band sits below the
consumer's `--regen-below 5` (drop + re-seed) threshold on purpose: a
10-15% sample is meant to be regenerated. Accepted edge: a non-WER
FAIL/REVIEW outcome (a confirmed drop, or a keyword miss at low WER) leaves
the rating untouched. The rating stays keyed off the main raw WER even at
validation level 1+: a validation `FAIL` never downgrades it.

A missing `pyyaml` (the eval extra not installed) hits the startup
warn-and-skip gate: a loud stderr warning, exit 0, nothing on stdout — the
whole deliverable is skipped, same as a missing `jiwer` or
`faster-whisper`. A pyyaml import failure at merge time (a runtime-only
failure, e.g. a broken install mid-session) warns once on stderr and skips
only the YAML step; the eval itself still runs and exits 0. A corrupt or
unreadable sidecar warns once and is treated as absent: the sample re-runs
and the file is left as-is, never overwritten.

### First run, downloads, and wall time

- The faster-whisper `small` model downloads roughly 460 MB on first
  transcription (run on CPU as int8). Use `--model-size base` for a smaller,
  faster, less accurate escape hatch.
- The synthesis side uses the shared pocket-tts model cache, so the ~1 GB
  pocket-tts weights download on first use, exactly like the main CLI.
- Per-sample wall time is CPU-bound: each sample pays a synthesis pass plus
  a transcription pass, and both are slow. Results stream to stdout as each
  sample finishes; there is no cap on folder size.

### Exit codes and scriptability

- The `pocket-tts-eval` script is always registered, even on a base install
  without the extra. `--help` is fully offline: it never loads a model or
  touches the network.
- **Warn-and-skip.** Without the eval extra the command prints a loud
  warning on stderr and exits 0 with nothing on stdout. Scripts must check
  stdout, not just the exit code.
- Success exits 0 even when the scores are bad (`FAIL`/`WARN`/`REVIEW` are
  verdicts, not errors).
- Usage errors exit 2 with the reason on stderr: missing sample path,
  missing `--text-file`, empty folder ("no audio files"), unknown
  `--transcriber`, a bad `--high-validation` or `--min-rating` value, or a
  non-English `--language` combined with `--high-validation 1` or `2`.
- There is no `--json` flag: the `.log` stable headers are the scriptable
  surface.

## Markers

Inline markers steer the run construction. They are written `<|tag|>` or
`<|tag:value|>` and are stripped before synthesis; **unknown** and malformed
markers stay literal in the output.

| Marker | Effect |
|---|---|
| `<\|lang:CODE\|>` | switch language (`en`/`fr`/`de`/`es`/`it`/`pt`, or a full name). Re-derives the current voice under the new language and resets the style. |
| `<\|voice:NAME\|>` | switch voice: a voice-pack id, a predefined pocket-tts voice name, or an `hf://` / `http(s)://` / path source. |
| `<\|style:NAME\|>` | switch to a style variant of the active voice (reverts to the base voice at each newline). |
| `<\|pause\|>` / `<\|pause:MS\|>` | insert a silence pause (default `250 ms`; `MS` is a non-negative integer of milliseconds). Ellipses (`...`, `…`) in text map to this marker by default; `--no-ellipsis-pause` disables the mapping. |
| `<\|set_emoji:MODE\|>` | set the emoji policy: `strip` / `describe` (default) / `keep`. |
| `<\|expansion:on\|>` / `<\|expansion:off\|>` | toggle contraction/acronym expansion. |
| `<\|normalizer:on\|>` / `<\|normalizer:off\|>` | toggle text normalization. |
| `<\|numbers:spell\|>` / `<\|numbers:off\|>` | spell out numbers (or leave them as-is). |
| `<\|rescan\|>` | re-scan the voice-pack index on demand. |

Newlines are meaningful: they revert the style to the active voice's base, and
in `paragraph` chunk mode double newlines separate chunks. The **voice**
persists across newlines; `<|lang|>` resets the style.

## Voice packs

Local voice packs live under the **voices root** —
`$POCKET_TTS_VOICES_DIR`, default `./voices` — one subdirectory per voice id.
(See [`voices/README.md`](voices/README.md) for the full reference.)

```
voices/
└── alba/
    ├── speaker_en.wav            # base voice, English
    ├── whisper_en.wav            # style variant "whisper", English
    ├── speaker_fr.wav            # base voice, French
    └── speaker_en.safetensors    # auto-generated sidecar (never committed)
```

Every file is `<NAME>_<LANG>.<ext>` where `<ext>` ∈ {`wav`,`mp3`,`ogg`,`flac`}:
`speaker_*` is the base voice (case-insensitive) and any other `<NAME>` is a
style. `<LANG>` is a short code (`en`/`fr`/`de`/`es`/`it`/`pt`).

**Sidecars.** The first time a local `.wav`/`.mp3` voice is loaded, the
resolver exports a precomputed model state to a same-stem `.safetensors`
sidecar; later loads read it directly (no re-encoding). A sidecar is never
reused across languages, and in the index a sidecar beats its audio file.
`.ogg`/`.flac` are indexed as audio but never exported.

**Ref length cap.** A local or URL reference longer than 30 s is clipped at
the nearest silence at-or-before 30 s (hard cut at exactly 30 s when no
silence qualifies) before conditioning, with a one-time warning naming the
source and both durations. References of 30 s or less pass through
byte-identical. Sidecars exported from pre-change full-length audio keep
serving until deleted (delete the sidecar to re-clip).

**Resolution.** `<|voice:NAME|>` tries (1) `voices/NAME/speaker_<lang>`
(sidecar preferred), (2) a predefined voice name or an `hf://`/URL/path
source, (3) the model's built-in state (an ERROR is logged). A `<|style|>`
never falls back to predefined/URL sources — it tries
`voices/<voice>/<style>_<lang>`, then `voices/<voice>/speaker_<lang>`, then
the built-in state.

The index is scanned explicitly (`scan()` / `reload()`); there is **no file
watcher and no background thread** — use `<|rescan|>` in the stream or restart
the process to pick up changes.

## Multilingual + model cache

`pocket_tts_stream.model_cache.ModelCache` loads at most `--max-models`
models at once (least-recently-used) and evicts a language's model after
`--model-idle-time` seconds idle. This is the **only** place models are
loaded — neither the CLI nor the pipecat service reloads weights per run. The
language currently in use is protected from eviction, so a mid-stream
language switch never drops a live model.

**Memory guidance:** the 24-layer models are large. The default
`--max-models 4` is fine for a handful of languages, but for a typical
English + French setup set `--max-models 2` to keep resident memory down.

## Removed legacy flags

The rewrite dropped three legacy flags that no longer map onto the streaming
architecture. They are **not** available:

| Removed flag | Why / what replaced it |
|---|---|
| `-c, --chunk-size` | Fixed word-count chunking is replaced by semantic chunking: `--mode paragraph\|sentence` plus a `--max-chars` cap (character-based, clause-aware). |
| `--no-copy-state` | The streaming executor always copies state per run (correctness under per-language serialized models); there is no longer a knob to disable it. |
| `--reset-every` | Per-run state is managed by `build_runs` and the model cache; no manual reset cadence is needed. |

## pipecat wiring

`PocketTTSService` is a pipecat `TTSService` that synthesizes through the
shared pipeline. Wire it into a standard pipecat 1.8 pipeline:

```python
from pipecat.clocks.system_clock import SystemClock
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.utils.asyncio.task_manager import TaskManager

from pocket_tts_stream.model_cache import ModelCache
from pocket_tts_stream.paths import DEFAULT_SINK_RATE
from pocket_tts_stream.server import PocketTTSService
from pocket_tts_stream.state import VoicePackIndex

model_cache = ModelCache()  # shared across all languages
index = VoicePackIndex("./voices")
index.scan()

service = PocketTTSService(
    model_cache,
    index,
    default_language="en",
    default_voice=None,  # None -> the model's built-in voice
    default_style=None,
    name="pocket-tts",
)

pipeline = Pipeline([source, service, sink])
await pipeline.setup(
    FrameProcessorSetup(
        clock=SystemClock(),
        task_manager=TaskManager(),
        pipeline_worker=None,
        audio_out_sample_rate=DEFAULT_SINK_RATE,  # 24 kHz = the model's native rate
    )
)
```

`run_tts(text, context_id)` streams `TTSAudioRawFrame`s (int16, 24 kHz mono)
and, for a run without a usable model/state, yields an `ErrorFrame` instead of
raising. Runs sharing a model are **serialized** by a per-language
`asyncio.Lock` held across the whole stream — pocket-tts is not thread-safe.
A fully runnable example (text source → service → WAV file) is
[`examples/pipecat_pipeline.py`](examples/pipecat_pipeline.py).

The service shares `build_runs`, so it inherits the default-on ellipsis→pause behavior.

### Realtime DSP post-processing (`TtsDspProcessor`)

To apply the postproc DSP chain (DC block → high-pass → leveling → soft clip
→ limiter) to the service's audio, insert
`pocket_tts_stream.pipecat_postproc.TtsDspProcessor` between the TTS service
and the transport:

```python
from pocket_tts_stream.pipecat_postproc import TtsDspProcessor

pipeline = Pipeline([source, tts, TtsDspProcessor(), transport.output()])
```

- **Mono-only.** The transport owns the channel count; a frame with
  `num_channels != 1` is refused with an upstream `ErrorFrame` and the
  pipeline keeps running. There is no stereo in the pipecat path.
- **Realtime-safe.** No offline / neural stages: they buffer a whole run and
  may load models. `TtsDspProcessor.from_preset("best")` and
  `from_preset("best-fast")` both enable the full DSP chain and warn-and-skip
  the offline stages (one warning per skipped stage); an unknown preset name
  raises `ValueError` at construction.
- **State boundaries.** The processor resets its filter memory on a
  `TTSStartedFrame` or a change of the frames' `context_id` (the signals the
  frame stream carries); with neither, memory persists across chunks.
- **Budget.** Frames are processed inline in direct mode; the whole chain is
  bounded per frame (measured well under 1 ms at 24 kHz), so it never builds
  a backlog.

## Known issues

**Stale built-in voices (pocket-tts 3.0.2).** On pocket-tts 3.0.2, the
model's built-in / predefined voices (e.g. English → `alba`) use an
embedding that is commit-pinned upstream (`hf://…@e81d79e`) and can be
stale versus the current weights, producing quiet / early-EOS audio.
The practical rule: always pass an explicit `--voice` with a local
audio file (`wav`/`mp3`/`ogg`/`flac`) or an `hf://` URL (a fresh
embedding is then computed). This is an upstream kyutai/pocket-tts
issue, not a stream-wrapper bug; the CLI now warns once when the
default voice is a predefined/built-in one.

## CPU-first, GPU, and quantization

This toolkit is **CPU-first**: it defaults to CPU, with `torch.set_num_threads`
tuned for it. Whether a GPU helps is hardware-dependent (strong single-thread
CPUs such as Apple Silicon showed no speedup; a T4-class GPU measured ~2.6×).
There is no `--device` flag — device selection is up to the caller
(`model.to("cuda")`).

**Quantization (`--quantize`) caveats:**

- It is **CPU-only**: a CUDA model raises `NotImplementedError`.
- It quantizes the **flow LM only** — the Mimi audio codec is *not*
  quantized — so the total memory savings are less than the "48% of the
  model" figure in pocket-tts' docstring (that figure refers to the flow LM).
- The optional **torchao** backend declares `torch>=2.11`. A fresh `uv sync`
  satisfies that, but installing torchao on top of an *older pinned* torch
  (e.g. chosen for a GPU driver) can break `quantize=True` even on CPU.

## Repo layout

```
pocket_tts_stream/
  cli.py            # Typer CLI (pocket-tts-stream / generate_stream_v2)
  server.py         # pipecat PocketTTSService
  pipecat_postproc.py  # pipecat TtsDspProcessor (realtime mono DSP)
  postproc.py       # DSP stage chain + offline stage registry
  stereo_wav.py     # stereo WAV writer mirror + interleaved PCM helper
  tts_run.py        # per-run streaming executor
  model_cache.py    # LRU + idle multilingual model cache
  state.py          # Run dataclass + VoicePackIndex
  paths.py          # VOICES_ROOT / MODELS_DIR / DEFAULT_SINK_RATE
preprocessing/
  pipeline.py       # build_runs (the single source of truth)
  markers.py        # marker scanner + voice/style/lang resolution
  normalizer.py  segmentation.py  expand.py  emoji.py  pause.py  chunker.py
voices/README.md                    # voice-pack reference (audio files are git-ignored)
examples/pipecat_pipeline.py        # runnable text -> service -> WAV pipeline
generate_stream_v2.py               # repo-root shim -> pocket_tts_stream.cli
tests/                            # per-module test files + shared conftest.py
```

## What's committed

Only source, docs, and tests are tracked. Voice-pack **audio** and
`.safetensors` sidecars under `voices/` are git-ignored and never committed,
and the codegraph index / scratch files are not part of the package.

## Experimental parallel mode

**Status: experimental** — implemented on branch `exp/parallel-chunks`, not
merged to `main`. The sequential path is the default and its behavior is
unchanged; parallel mode is strictly opt-in.

`--parallel N` (default `0` = off) splits the text's audio runs across a pool
of `spawn` worker processes, each with its own CPU-only model copy. The pool is
created and pre-warmed before run construction so worker boot overlaps the
serial setup, the parent synthesizes the first audio run itself (run-0 fast
path) on the CLI's already-warm model cache, and every completed run is
re-emitted in stream order — WAV content and `--subtitles` timing keep their
sequential shape.

```bash
uv run pocket-tts-stream "..." -o out.wav --parallel 2
```

| Rule | Detail |
|---|---|
| CPU-only | Refused with exit 2 when CUDA is available — the spawn pool is a CPU design. |
| No `--quantize` | `--quantize` + `--parallel` is refused with exit 2 (torchao + spawn is untested in v0). |
| Worker clamping | `N` is capped at 8, then clamped by `min(N, CPU cores − 1, audio runs, RAM budget)`. The RAM budget comes from the per-model RSS table in `pocket_tts_stream/parallel_budget.py` (e.g. `french_24l` ≈ 2308 MB per worker). |
| Window | `--parallel-window K` bounds jobs in flight (default `0` = 2× workers; clamped ≥ workers). |
| Timeout | Every run has a `timeout_s=120` budget (no CLI override in v0): a wedged worker is terminated, the pool is rebuilt, and the run is retried — after a second loss it is skipped as silence. A worker that dies (OOM kill) is handled the same way. The process never hangs on a wedged worker. |

**Memory-table staleness:** pocket-tts is deliberately unpinned, so the
per-model RSS values in `parallel_budget.py` can go stale. They were measured
2026-09-09 on pocket-tts 3.0.2 (fresh-subprocess VmHWM, including the
~23 MB interpreter base); an unknown language falls back to the largest
measured value, so the budget can only get more conservative. Re-probe the
live models before trusting the numbers on a different pocket-tts version.

**Merge criteria** (numeric, on the acceptance fixtures — a short English
batch and `chunking_test.txt` through `french_24l`, all with a fixed seed):
wall speedup ≥ 1.5× at `--parallel 2` vs sequential; parallel TTFB ≤
sequential TTFB + 10%; peak RSS ≤ (parent RSS + workers × per-model RSS) ×
1.2, with the per-model RSS summed over the batch's distinct languages; and
`--parallel 1` within ±10% of sequential wall time (no-regression guard).
Measured numbers and verdicts live in
`.omo/evidence/task-6-acceptance.txt` (not tracked).
