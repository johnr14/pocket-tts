# Handoff: French Voices — Hybrid Pocket-TTS Distillation

Date: 2026-12-24. Status: HANDOFF — ready for an executor to start.
Repo: `/home/rek/github/pocket-tts/` (pocket-tts clone + `rekriux/` subdir with the user's own code).

## 0. What we are doing

Generate **any number of new French voices**, with the teacher being
**Pocket-TTS + reference-audio cloning**. The plan is the **hybrid approach**:

1. Build a French seed-text corpus from two SFT/plain-text datasets.
2. Generate cloned-voice audio with Pocket-TTS (reference audio → voice_state → corpus).
3. Fine-tune the **24-layer French teacher** (`french_24l.yaml`) on the cloned-voice corpus.
4. Distill the fine-tuned teacher into an **8M French student** (custom english_7m-style config).
5. Verify with the existing WER/audio-quality eval harness.

The student is **shared** — one 8M model speaks any number of voices via runtime
reference-audio cloning (no retraining per voice).

## 1. Where to work

`/home/rek/github/pocket-tts/` — the pocket-tts clone. Its `rekriux/` subdirectory
contains the user's own code (a CPU-first streaming TTS toolkit built on pocket-tts).

**Reuse the existing code in `rekriux/`:**

| What | Where | Notes |
|---|---|---|
| Text preprocessing pipeline (chunking, normalization, emoji, expansion, markers) | `rekriux/preprocessing/pipeline.py` (`build_runs`) | Single source of truth for text → runs. **Reuse for the seed-text processing.** |
| Chunker (paragraph/sentence, max_chars=120) | `rekriux/preprocessing/chunker.py` | `chunk(text, mode="paragraph", max_chars=120)` |
| Normalizer (NFC, punctuation→ASCII, currency, ligatures) | `rekriux/preprocessing/normalizer.py` | `normalize(text)` |
| Contraction/acronym expansion (French-aware) | `rekriux/preprocessing/expand.py` | `expand(text, lang)` |
| Emoji handling | `rekriux/preprocessing/emoji.py` | `apply_emoji(text, mode)` |
| Eval harness (WER/CER + error taxonomy) | `rekriux/pocket_tts_stream/eval_harness/` | `pocket-tts-eval` CLI; French passage built in |
| Eval runner | `rekriux/pocket_tts_stream/eval_harness/runner.py` | `run_eval(...)` |
| Eval transcriber (faster-whisper) | `rekriux/pocket_tts_stream/eval_harness/transcribers.py` | `FasterWhisperTranscriber` |
| Eval corpus (French passage) | `rekriux/pocket_tts_stream/eval_harness/corpus.py` | `FR_ALTERNATE_PASSAGE`, `CLARA_PASSAGE`, `HARD_STRESS_PASSAGE` |
| Eval CLI | `rekriux/pocket_tts_stream/eval_cli.py` | `pocket-tts-eval` entry point |
| Voice packs (local voice dirs) | `rekriux/voices/` | `voices/<voice_id>/speaker_<lang>.wav` + sidecars |
| Synthesize driver | `rekriux/pocket_tts_stream/eval_harness/synthesize.py` | `synthesize_for_sample(...)` |

**Do NOT reinvent:** the preprocessing pipeline, the eval harness, the voice-pack
layout. All three are production-ready in `rekriux/`.

## 2. Input datasets

### 2a. Lucie-Training-Dataset (plain text, NOT SFT)

- URL: `https://huggingface.co/datasets/OpenLLM-France/Lucie-Training-Dataset`
- Path: `data/v1.1/natural/fr/<subset>/<file>.parquet`
- License: CC BY-NC-SA 4.0
- Format: **plain text corpus** (NOT SFT). Columns: `source`, `id`, `language`, `date`, `author`, `url`, `title`, `extra`, `quality_signals`, `text`.
- The `text` column is raw prose with markdown headers, LaTeX, etc.
- Subsets (file counts): Claire (19), GallicaMonographies (145), GallicaPress (399), Gutenberg (4), HAL (125), OpenEdition (58), RedPajama (4200), Theses (43), Wikipedia (127), Wikisource (32), Wiktionary (7), YouTube (1), + single-file: EuroparlAligned, AmendementsParlement, DiscoursPublics, Europarl, InterventionsParlement, LEGI, OpenData, QuestionsEcritesParlement.
- **Use:** the `text` column directly (after code-stripping + splitting). No prompt/response extraction needed.
- **Warning:** RedPajama (4200 files) is the bulk; the other subsets are smaller. Wikipedia (127) and Claire (19) are good natural-prose sources.

### 2b. kurakurai/scholar (SFT format)

- URL: `https://huggingface.co/datasets/kurakurai/scholar`
- Path: `data/Scholar_all-00000-of-00001.parquet`, `data/Scholar_bac-00000-of-00001.parquet`, `data/Scholar_cpge-00000-of-00001.parquet` (+ `scholar_all`, `scholar_bac`, `scholar_cpge` variants)
- License: ODC-BY
- Format: **SFT**. Columns: `messages` (list of `{role, content}`), `subject`, `difficulty`.
- 10970 rows in the `bac` subset. `messages` = [user (question), assistant (answer)].
- **Use:** extract `messages[0].content` (prompt) and `messages[1].content` (answer). For TTS seed text, use the **answer** (assistant) as the text to speak — it's the natural prose. The prompt is the question (also usable).
- Subsets: `all`, `bac`, `cpge` (bac = high-school level, cpge = preparatory classes, all = everything).

## 3. Processing script needed

**New script: `rekriux/scripts/build_seed_corpus.py`** (not yet written).

Steps:
1. **Load** both datasets (Lucie: `text` column; kurakurai/scholar: `messages` → extract prompt + answer).
2. **Strip code** — remove any code blocks (```...```), inline code (`...`), and LaTeX/math (`$...$`, `\frac`, `\begin{...}`). Lucie text has LaTeX (e.g. `$DC_{11}$`); kurakurai/scholar answers have LaTeX (e.g. `$E_c = \frac{1}{2} m v^2$`).
3. **Split to correct size** — split long text into chunks of ~200-400 chars (see §4). Use `rekriux/preprocessing/chunker.py` (`chunk(text, mode="paragraph", max_chars=400)`) or a simpler sentence splitter.
4. **Shuffle** — `random.Random(seed=42).shuffle(rows)`.
5. **Save** to a new dataset (parquet or jsonl) with **3 columns**:
   - `provenance` — `<dataset>/<subset>` (e.g. `lucie/Wikipedia`, `scholar/bac`)
   - `kind` — `prompt` or `answer` (for SFT); `text` for plain-text (Lucie)
   - `text` — the cleaned, split, code-stripped text
6. **Hold out** the first 200 rows for evaluation (never train on them).

**Code-stripping rules (concrete):**
- Remove ```` ``` ```` fenced code blocks (```...```).
- Remove inline code (backtick ... backtick).
- Remove LaTeX math: `$...$`, `\(...\)`, `\[...\]` — replace with a placeholder or drop the sentence.
- Remove markdown headers (`#`, `##`, `###`), bold (`**...**`), italic (`*...*`), links (`[text](url)` → `text`).
- Remove URLs (`https?://...`).
- Remove Lucie's `[speaker001:]` / `[speaker002:]` markers.
- Then run `rekriux/preprocessing/normalizer.py` (`normalize`) on the result.

## 4. What length is best?

**Recommendation: ~200-400 chars per chunk (~40-80 tokens, ~10-20 s of audio).**

- Pocket-TTS internally chunks text at `MAX_TOKEN_PER_CHUNK=50` tokens per chunk.
- The user's preprocessing pipeline chunks at `max_chars=120` (paragraph mode).
- For a corpus of seed text to generate audio, you want each chunk to be a natural utterance — 1-3 sentences, ~10-20 s of audio.
- **Too short** (<100 chars): generates <5 s of audio, wasteful per-call overhead, weak voice adaptation.
- **Too long** (>600 chars): generates >30 s of audio, exceeds pocket-tts's 50-token chunking, and the preprocessing pipeline's 120-char budget — the model will chunk it internally anyway.
- **Sweet spot: 200-400 chars** (~40-80 tokens, ~10-20 s audio). This aligns with pocket-tts's 50-token chunking and the 120-char preprocessing budget.

## 5. Q1: Approximate total voice time to finetune the 24l and to distil the student

**The corpus is shared** — the same cloned-voice audio is used for both the finetune (24l) and the distillation (student). You generate it once.

### Finetune the 24l teacher (new voice)

- The 24l French teacher is ~95M params (6→24 layers, d_model 1024, hidden_scale 4).
- `finetune.yaml` path: continues from the released French model, trains on the cloned-voice corpus.
- **Minimum viable: ~10 h of cloned-voice audio** (enough to adapt the voice timbre).
- **Recommended: ~50 h of cloned-voice audio** (robust voice adaptation).
- **Strong: ~100 h+** (approaching the 200 h minimum for a new language).
- Reference points: Paradee uses 12,000 sentences = 23.9 h; pocket-tts scratch uses 200 h (minimum) to 2000 h (strong); Czech finetune used 976 h to hit 12% WER by 10k steps.
- **For a new voice (not a new language), ~50 h is the right target.** This is enough to adapt the 24l teacher to the voice without the 200 h cost of a new language.

### Distill the student (8M)

- The student distillation uses the **same corpus** (~50 h).
- `depth_distill.yaml`: 200k steps at batch 64 (~5.3 h on one H100).
- The distillation is **cheaper in compute** than the finetune (200k steps vs 15k-250k steps) but uses the **same voice time**.
- **Total voice time: ~50 h** (shared corpus). The finetune and distillation are two training runs on the same audio.

### Concrete numbers

| Step | Corpus size | Steps | Compute (1 H100) |
|---|---|---|---|
| Finetune 24l teacher | ~50 h audio | 15k-250k (WER plateaus ~15k) | ~5-20 h |
| Distill 8M student | ~50 h audio (same) | 200k | ~5.3 h |

## 6. Q2: Is there an 8M pocket-tts student available to finetune?

**No.** There is no 8M French student. The only small student is English-only:

- `english_7m_2026-10` — 6.9M params (4.3M flow LM + 2.6M decoder). Config: d_model 224, 8 layers, drifting head, PCA text table (rank 64), z_dim 64, attn_dim 512, num_kv_heads 2, flow depth 4 dim 192. **English only.**
- The released French model is **~95M** (6 layers, d_model 1024, hidden_scale 4) — not 8M.
- The 24l French teacher is **~95M** (24 layers, d_model 1024) — not 8M.

**So it is a new model distillation.** You need to:
1. Create a custom small config for French (english_7m-style: d_model 224, 8 layers, drifting head, PCA text table, z_dim 64, attn_dim 512, num_kv_heads 2, flow depth 4 dim 192).
2. Distill from the fine-tuned 24l French teacher via `depth_distill.yaml`.

**Do NOT try to finetune the english_7m English student on French data** — it has a different tokenizer (English SentencePiece) and a different architecture (d_model 224). It would need a full re-train, not a finetune.

## 7. The hybrid plan (concrete steps)

### Step 1: Build the seed corpus
- Write `rekriux/scripts/build_seed_corpus.py` (see §3).
- Output: `rekriux/data/seed_corpus.parquet` (3 columns: `provenance`, `kind`, `text`).
- Hold out first 200 rows.

### Step 2: Generate cloned-voice audio
- Write `rekriux/scripts/gen_corpus_pocket_tts.py`:
  - Load `french_24l.yaml` (or `french.yaml`) via `TTSModel.load_model(language="french_24l")`.
  - Build `voice_state` from reference audio **once** per voice (`get_state_for_audio_prompt(ref_audio)`).
  - For each seed-text row: `generate_audio(voice_state, text, copy_state=True)` → write WAV at 24 kHz.
  - Reuse `voice_state` across all sentences (copy_state=True preserves it).
  - Export `voice_state` to safetensors once (`export_model_state`) for fast reload.
- Output: `rekriux/data/corpus/<voice_id>/<row_id>.wav` (24 kHz).
- **Any number of voices:** one corpus per voice, same seed text.

### Step 3: Fine-tune the 24l teacher
- Copy `finetune.yaml` → `rekriux/configs/finetune_french_24l.yaml`:
  - `model_config: pocket_tts/config/french_24l.yaml`
  - `start_from_pretrained: true`
  - `data.train_jsonl: data/corpus/<voice_id>/manifest.jsonl` (built by Step 2)
  - `data.valid_jsonl: data/corpus/<voice_id>/valid_manifest.jsonl`
  - `max_steps: 15000` (WER plateaus ~15k)
  - `run_dir: runs/finetune_french_24l`
- Run: `uv run training/train.py rekriux/configs/finetune_french_24l.yaml`
- Verify: WER/UTMOS improves on the held-out 200 rows.

### Step 4: Distill the 8M student
- Create `rekriux/configs/french_7m.yaml` (english_7m-style, French):
  - `flow_lm.transformer.d_model: 224`, `num_layers: 8`, `num_heads: 8`, `hidden_scale: 1`, `attn_dim: 512`, `num_kv_heads: 2`
  - `flow_lm.flow.depth: 4`, `flow.dim: 192`, `flow.type: drifting`
  - `flow_lm.lookup_table.dim: 224`, `rank: 64`, `n_bins: 4000`
  - `flow_lm.z_dim: 64`
  - `mimi.outer_dim: 128`, `mimi.quantizer.output_dimension: 128`
  - `mimi.decoder_seanet.dimension: 128`, `mimi.decoder_transformer.d_model: 128`
- Create `rekriux/configs/depth_distill_french.yaml`:
  - `model_config: rekriux/configs/french_7m.yaml`
  - `distill_teacher_config: pocket_tts/config/french_24l.yaml`
  - `distill_teacher_overrides: { flow_lm.transformer.num_layers: 24 }`
  - `distill_teacher_weights: runs/finetune_french_24l/checkpoint_XXXXXX.pt`
  - `distill_cfg_coef: 2.0`
  - `max_steps: 200000`
- Run: `uv run training/train.py rekriux/configs/depth_distill_french.yaml`
- Verify: WER/UTMOS at parity with the fine-tuned 24l teacher.

### Step 5: Verify with the eval harness
- Use the existing `rekriux/pocket_tts_stream/eval_harness/` (`pocket-tts-eval`):
  - `uv run pocket-tts-eval <voice_id>.wav --language fr`
  - Check WER/CER + error taxonomy. French passage is built in (`FR_ALTERNATE_PASSAGE`).
- Compare the 8M student against the 24l teacher.

## 8. Reference audio (voice cloning)

- Pocket-TTS cloning is reference-audio only (no transcript needed).
- Reference format: any audio file (wav/mp3/ogg/flac), 5-30 s of clear speech.
- The reference is resampled to 24 kHz automatically.
- `get_state_for_audio_prompt(ref_audio)` → `voice_state` (cached, lru_cache maxsize=2).
- `export_model_state(voice_state, "ref.safetensors")` → fast reload later.
- **Any number of voices:** one reference audio per voice, one corpus per voice, one finetune per voice (or one shared finetune if the voices are similar).

## 9. Verification steps

1. Confirm Pocket-TTS French model loads and generates (reference audio → waveform).
2. Confirm the seed corpus builds (3 columns, code-stripped, shuffled, held-out 200).
3. Confirm the cloned-voice corpus generates (one WAV per row, 24 kHz).
4. Confirm the 24l teacher finetunes (WER improves on held-out 200).
5. Confirm the 8M student distills (WER/UTMOS at parity with the teacher).
6. Confirm multi-voice: one student, N reference audios, all generate.
7. Confirm the eval harness scores the student (WER/CER + error taxonomy).

## 10. Assumptions register

| Claim | Status | Evidence |
|---|---|---|
| Pocket-TTS French model is ~95M (not 8M) | assumed | Estimated from config (24 layers, d_model 1024, hidden_scale 4); not verified against a live checkpoint |
| english_7m is 6.9M | verified | config comment: "English model with 6.9M parameters" |
| Pocket-TTS voice cloning is reference-audio only | verified | phonon-pocket-tts-teacher-investigation.md §3 |
| Pocket-TTS depth_distill bakes CFG in | verified | depth_distill.yaml comment |
| Lucie dataset is plain text (not SFT) | verified | parquet schema: `text` column, no `messages` |
| kurakurai/scholar is SFT (messages) | verified | parquet schema: `messages`, `subject`, `difficulty` |
| Lucie RedPajama is the bulk (4200 files) | verified | file count from HF API |
| kurakurai/scholar bac subset has 10970 rows | verified | parquet row count |
| Pocket-TTS MAX_TOKEN_PER_CHUNK=50 | verified | phonon-pocket-tts-teacher-investigation.md §3 |
| Pocket-TTS finetune WER plateaus ~15k steps | verified | finetune_language.yaml comment |
| Pocket-TTS depth_distill 200k steps ~5.3h H100 | verified | training/README.md |
| Pocket-TTS scratch 400k steps ~17.5h H100 | verified | training/README.md |

## 11. What NOT to do

- Do NOT finetune the english_7m English student on French data (different tokenizer + architecture).
- Do NOT use VoxCPM2 as the teacher (the user chose Pocket-TTS + cloning).
- Do NOT reinvent the preprocessing pipeline or eval harness (reuse `rekriux/`).
- Do NOT train from scratch (the 24l teacher is released; finetune it).
- Do NOT use the Paradee pipeline (the user chose Pocket-TTS).
