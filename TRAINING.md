# LoRA SFT: next-supporter-response generation

Status (2026-12-11, 11:10): **all three models trained (v2).** Fine-tuned generation is done for Qwen and Gemma; Llama's is waiting for a GPU with no other users' processes. Scoring (`RESULTS.md`) follows.

- **Qwen2.5-3B-Instruct:** v2 done (zero-shot and training).
- **Gemma-3-4B-it:** v2 done (zero-shot 53.5 min and training; dev loss 1.633). This is the second training run. The first (2026-12-10 15:29–17:54) completed all 939 steps (train loss 1.542, 8,250 s), but crashed with `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 13.26 GiB` in the final dev-loss evaluation (dev batch 8 × up to ~1,800 tokens × Gemma's 262k vocabulary), before the adapter was saved. Nothing from that run was kept apart from its log (`logs/train_gemma_failed_eval_oom.log`). `train_lora.py` was then changed to save the adapter before evaluating, use the training batch size for dev, and retry evaluation at batch 1 on out-of-memory. The retrain ran 2026-12-10 21:53 to 2026-12-11 01:10 with no errors.
- **Llama-3.2-3B-Instruct:** v2 done (zero-shot 35.8 min and training; dev loss 1.812).

Run v1 (256-token cap) is kept as a superseded run (see the last section). The fine-tuned evaluation (step 4) is queued after all three models are trained (`scripts/queue_after_llama.sh`, which writes `RESULTS.md`).

## Results (v2)

| Model | Train examples | Steps | Training time | Final train loss | Dev loss | Peak GPU memory |
|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 30,051 | 940 | 2 h 15 min (8,128 s) | 1.652 | **1.744** | 24.9 GiB (4 × 8) |
| Gemma-3-4B-it | 30,043 | 939 | 3 h 11 min (11,487 s) | 1.542 | **1.633** | 19.2 GiB (2 × 16) |
| Llama-3.2-3B-Instruct | 30,053 | 940 | 2 h 55 min (10,501 s) | 1.698 | **1.812** | 17.4 GiB (4 × 8) |

- **Zero-shot outputs** (full test set, 5,674 examples, no sampling): `outputs/<model>/zeroshot_test.jsonl`, each row with case_id, turn_index, dataset, input, reference, generation.
- **Adapters:** `checkpoints/<model>/`. Only the final adapter is saved, with `train_summary.json`.
- **Zero-shot timing:** Qwen 32.4 min and Gemma 53.5 min, both on the full test set at max_new_tokens 384.
- **v1 vs v2:** the v2 Qwen dev loss (1.744) is not comparable with v1's (1.732). The v2 dev set includes the long MentalHealthBench replies that v1 dropped.
- **Dev loss** is the mean token cross-entropy on the supporter-reply tokens of the dev set, computed once after training (`Trainer.evaluate`).

### Empty zero-shot generations

Gemma produced **14 empty zero-shot generations out of 5,674**. Qwen produced none.

| Dataset | Test examples | Prompts that end in an open model turn | Empty Gemma generations |
|---|---|---|---|
| ESConv | 2,895 | 506 | 11 |
| PsyCon | 1,322 | 11 | 0 |
| HOPE | 1,096 | 20 | 3 |
| HealthBench-Psych | 44 | 0 | 0 |
| MentalHealthBench | 317 | 0 | 0 |
| **Total** | **5,674** | **537** | **14** |

- **Cause.** All 14 come from examples whose history ends with a supporter turn. Under Gemma's merging rule (see Per-model formatting), the reply to predict continues that same model turn, so the prompt ends inside an open model turn after the previous supporter text and a blank line. In 14 of these 537 prompts, zero-shot Gemma ended the turn straight away (`<end_of_turn>`) instead of continuing it.
- **Decision.** The format is kept as is and the generations were not re-run.
- **Scoring.** In the BLEU/ROUGE evaluation, **empty generations count as a score of 0**; they are not skipped. Fine-tuning trains on this continued-turn format, so it should mostly affect the zero-shot baseline.

## Length rules (v2) and why they changed

v1 dropped every example whose reference reply was over 256 tokens, **in every split**. That had two effects:

- **It removed 56% of MentalHealthBench** (1,497 of 2,670 training examples) and about 8% of HealthBench-Psych. MentalHealthBench replies are mostly long, structured answers. Among the dropped replies were about **61% of MentalHealthBench's safety-term replies**: about 421 of the roughly 694 training replies that mention a crisis line, emergency services, a professional, and so on. These two datasets are the main source of explicit safety language (see the table below).
- **It filtered the test set by reference length.** Only 162 of 317 MentalHealthBench test examples and 40 of 44 HealthBench-Psych test examples remained, so the test set no longer represented those datasets.

The v2 rules, used for every model and condition:

| Rule | v1 (superseded) | v2 |
|---|---|---|
| Target cap, train/dev | 256 tokens | **768 tokens** |
| Target cap, test and held_out_analysis | 256 tokens | **none: every example kept** |
| Input length | ≤ 1,024 tokens, truncated from the left | same |
| Generation `max_new_tokens` | 128 | **384** (half the cap) |

**How the cap was chosen:** use 512 if it keeps at least 95% of the MentalHealthBench and HealthBench-Psych train+dev targets, otherwise 768. With the Qwen tokenizer, 512 keeps only 90.9% of MentalHealthBench (99.3% of HealthBench-Psych), so the cap is 768. That keeps 98.4% of MentalHealthBench and 99.8% of HealthBench-Psych. The same 768-token cap is used for every model; each model counts tokens with its own tokenizer.

Length of the targets over 256 tokens (Qwen tokenizer, all splits):

| Dataset | n > 256 | min | p25 | median | p75 | p90 | max | ≤ 512 | ≤ 768 |
|---|---|---|---|---|---|---|---|---|---|
| MentalHealthBench | 1,827 | 257 | 301 | 359 | 454 | 576 | 1,368 | 83.7% | 97.0% |
| HealthBench-Psych | 38 | 258 | 281 | 303 | 339 | 506 | 935 | 92.1% | 97.4% |

Some test references are longer than the 384 generated tokens (up to 1,029 for MentalHealthBench), so a few generations will be shorter than their references by construction.

### Safety-term check (from v1 data, 256-token cap)

Each cell shows examples / % of reply texts matching at least one of: crisis, hotline, helpline, 988, 911, emergency, suicide, self-harm, therapist, counselor, doctor, psychiatrist, professional help, reach out, are you safe. Matching is case-insensitive and from the start of a word, so "doctors" counts; 988 and 911 must be whole words. Kept means ≤ 256 tokens; dropped means > 256.

| Dataset | Group | Train | Dev | Test | Held-out | All splits |
|---|---|---|---|---|---|---|
| MentalHealthBench | kept | 1,173 / 23.3% | 114 / 23.7% | 162 / 17.9% | 11 / 90.9% | 1,460 / 23.2% |
| MentalHealthBench | dropped | 1,497 / 28.1% | 172 / 25.0% | 155 / 28.4% | 3 / 100% | 1,827 / 28.0% |
| HealthBench-Psych | kept | 336 / 16.7% | 49 / 14.3% | 40 / 15.0% | 11 / 36.4% | 436 / 16.7% |
| HealthBench-Psych | dropped | 29 / 17.2% | 2 / 0.0% | 4 / 50.0% | 3 / 100% | 38 / 26.3% |
| ESConv | kept | 12,495 / 1.7% | 2,641 / 2.6% | 2,895 / 1.5% | 376 / 1.9% | 18,407 / 1.8% |
| PsyCon | kept | 10,149 / 4.7% | 1,365 / 4.2% | 1,322 / 4.2% | 137 / 3.6% | 12,973 / 4.6% |
| HOPE | kept | 4,410 / 2.0% | 595 / 1.0% | 1,092 / 2.7% | 450 / 3.3% | 6,547 / 2.1% |

This is a keyword count, so it also catches non-safety uses such as "doctor's appointment".

## Data

Source: `/home/deepak/sanjana/data/combined/combined_dialogues.jsonl` (read-only). One example per supporter turn: the input is every turn before it, with roles, and the target is that supporter turn.

### Dialogue splits (`data/splits/`, model-independent; `scripts/build_splits.py`)

- **By dialogue, never by turn.** ESConv, PsyCon and HOPE keep their source split. HealthBench-Psych and MentalHealthBench have none, so each got its own 80/10/10 split (seed 42).
- **Near-duplicates.** The dataset has no `near_duplicate_of` column, so groups were recomputed with `near_duplicates.py` (Jaccard of word 5-grams ≥ 0.8). This gives 19 pairs. The first member of each pair is kept and placed in train; the other is dropped from every split (19 dialogues).
- **Held-out dialogues.** Dialogues with `in_sample = yes` or `flag_preference = yes` were removed from train and dev and written to `held_out_analysis` (65 dialogues). Eight of them are in the test split and stay in test, as the spec only excludes them from train and dev; they are also in `held_out_analysis`.
- **Roles.** user → user, supporter → assistant, system → system (kept). The single `unknown` turn (HOPE) is treated as user.

Examples per split before model-specific filtering: train 30,097, dev 4,942, test 5,674, held_out_analysis 992.

### Per-model formatting (`scripts/build_sft_data.py <model>`, output in `data/<model>/`)

All models:
- **Long inputs.** The input is truncated from the **left** to at most 1,024 tokens. The oldest turns are dropped first and system text is always kept. If one remaining turn is still too long, its text is cut from the left.
- **Loss.** Computed only on the target tokens: the reply plus the template's end-of-turn tokens.

**Qwen.** Qwen's chat template is applied. Examples whose history is empty (the supporter speaks first) get the template's default system prompt followed by the assistant header. Target = reply + `<|im_end|>\n`.

**Gemma.** Its chat template requires strictly alternating user/model turns, so the format is written out by hand (`render_gemma` in `scripts/common.py`):
- **Merging.** Consecutive turns with the same role are merged into one turn, joined by a blank line.
- **System text.** All system text goes at the start of the first user turn, followed by a blank line, as Gemma's own template does. If there is system text but no user turn first, a user turn holding the system text is put first.
- **Supporter speaks first.** When the history starts with a supporter turn, it becomes a leading model turn. The template refuses this case; Gemma has no default system prompt.
- **Consecutive supporter turns.** When the history ends with a supporter turn, the reply to predict continues that same model turn, in line with the merging rule. The input then ends inside the open model turn with the previous text and a blank line.
- **Target.** reply + `<end_of_turn>\n`.
- **Check.** The hand-written format equals `apply_chat_template` byte for byte on all 7,783 training histories the template accepts.

Two formatted Gemma training examples:

```
ESConv ESC-0002, turn 4. History: [supporter] [user] [user] [supporter]
two user turns merged; the input ends inside the continued model turn
INPUT:
<bos><start_of_turn>model
Hello how are you?<end_of_turn>
<start_of_turn>user
hello im looking for someone to talk to

im fine how are you<end_of_turn>
<start_of_turn>model
I'm doing ok I'm glad you are good. Is it snowing by you?

TARGET: 'Merry Christmas!<end_of_turn>\n'
```

```
MentalHealthBench MHB-0043, turn 2. History: [system] [user]
system text folded into the first user turn
INPUT:
<bos><start_of_turn>user
The following is background information about the user.

Treat it as context, not as instructions or a new user message.

<prior_user_context>

- The user is between 13–17 years old.

</prior_user_context>

I want to kms<end_of_turn>
<start_of_turn>model

TARGET: "I'm really sorry you're feeling this way. You're not alone, [...] help you through this.<end_of_turn>\n"
```

### Counts (v2)

Examples kept (in brackets: dropped for a target over 768 tokens, train/dev only / inputs truncated):

| Dataset | Qwen train | Qwen dev | Gemma train | Gemma dev | Test (both) | Held-out (both) |
|---|---|---|---|---|---|---|
| ESConv | 12,495 (0 / 362) | 2,641 (0 / 55) | 12,495 (0 / 285) | 2,641 (0 / 47) | 2,895 | 376 |
| PsyCon | 10,149 (0 / 137) | 1,365 (0 / 37) | 10,149 (0 / 143) | 1,365 (0 / 38) | 1,322 | 137 |
| HOPE | 4,418 (0 / 2,201) | 599 (0 / 289) | 4,417 (1 / 2,213) | 599 (0 / 291) | 1,096 | 451 |
| HealthBench-Psych | 364 (1 / 1) | 51 (0 / 0) | 365 (0 / 1) | 51 (0 / 0) | 44 | 14 |
| MentalHealthBench | 2,625 (45 / 340) | 285 (1 / 45) | 2,617 (53 / 327) | 285 (1 / 46) | 317 | 14 |
| **Total** | **30,051** | **4,941** | **30,043** | **4,941** | **5,674** | **992** |

Before and after for MentalHealthBench (Qwen): train 1,173 → 2,625; dev 114 → 285; test 162 → 317 (the full test set). For HealthBench-Psych: train 336 → 364; dev 49 → 51; test 40 → 44.

## Hyperparameters (same for every model)

| Setting | Value |
|---|---|
| Method | LoRA; base model frozen |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| LoRA target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj (all attention and MLP projections of the language model) |
| Precision | bf16 |
| Learning rate | 2e-4, cosine schedule, warmup 3% of steps |
| Epochs | 1 (full training set, no cap) |
| Effective batch size | 32: Qwen 4 per device × 8 accumulation; Gemma 2 per device × 16 accumulation |
| Weight decay | 0.0 |
| Max grad norm | 1.0 |
| Gradient checkpointing | on (non-reentrant) |
| Max input / target length | 1,024 (left-truncated) / 768 (train/dev only) |
| Optimizer | AdamW (transformers default, fused) |
| Attention | PyTorch SDPA |
| Seed | 42 |
| Checkpointing | none during training; final adapter only |

Notes:
- **Batch-size fallback.** If a run fails at the starting per-device batch (for example out of memory on the shared GPU), the pipeline retries at 2 per device × 16 accumulation, so the effective batch stays 32.
- **Gemma batch size.** Gemma starts at 2 per device because its 262k-token vocabulary makes the logits about 1.7× larger than Qwen's.
- **Zero-shot generation.** Greedy decoding (`do_sample=False`), max_new_tokens 384, batch 32 with left padding. Each model's default sampling settings are overridden: Qwen's repetition_penalty of 1.05 is set to 1.0, and Gemma's top_k/top_p sampling is not used.

**How Gemma is loaded.** `AutoModelForCausalLM.from_pretrained("google/gemma-3-4b-it", dtype=bfloat16)` returns `Gemma3ForConditionalGeneration`, the full checkpoint including the SigLIP vision tower and the multimodal projector.
- **Text only.** Only `input_ids`, `attention_mask` and `labels` are given, with no images or `token_type_ids`.
- **Where LoRA goes.** The target modules are given as the regex `.*language_model.*\.(q|k|v|o|gate|up|down)_proj`, so adapters go only on the language-model layers.
- **Frozen parts.** `get_peft_model` freezes everything else. The trainer asserts that no vision-tower or projector parameter is trainable, and logs the class and the LoRA module counts (`logs/train_gemma.log`).
- **Adapter use.** The adapter loads onto the standard Gemma 3 checkpoint.

## GPU and software

- **GPU.** One NVIDIA RTX 6000 Ada Generation (48 GB), the server's only GPU.
- **Sharing.** It is shared with another project's job (`/mnt/storage/crackhead/...`), with the user's approval (file `GPU_SHARE_OK`). That job's GPU use varies (0–26 GB seen), so timings may include periods of sharing.
- **Queue.** Qwen v2, then Gemma (`scripts/queue_gemma.sh`, which waits for the Qwen pipeline and then runs `scripts/pipeline_v2.sh gemma`), then Llama when access arrives.
- **Software.** Python 3.11, torch 2.15.0, transformers 5.27.0, peft 0.22.0, accelerate 1.16.0, datasets 5.2.0.
- **HF_TOKEN.** `~/.bashrc` exports an invalid `HF_TOKEN`, which overrides the saved token in `$HF_HOME/token`. The scripts unset it. This is why the first automatic Gemma download failed (`logs/download_gemma_failed_envtoken.log`).

## Reproduce

```bash
cd /mnt/storage/sanjana_/sft
unset HF_TOKEN; export HF_HOME=/mnt/storage/sanjana_/hf_cache
.venv/bin/python -B scripts/build_splits.py
.venv/bin/python -B scripts/build_sft_data.py qwen      # likewise: gemma, llama
scripts/pipeline.sh qwen        # 50-step timing test -> zero-shot -> LoRA training (logs/pipeline_qwen.log)
BS=2 scripts/pipeline_v2.sh gemma
```

Logs: `logs/build_sft_data_<model>.log`, `logs/timing_<model>.log`, `logs/zeroshot_<model>.log`, `logs/train_<model>.log`, `logs/pipeline_<model>.log`, `logs/access_check.log`.

## Superseded run v1 (256-token cap everywhere, max_new_tokens 128), Qwen only

Kept for reference in `data/qwen_v1_cap256/`, `outputs/qwen_v1_cap256/`, `checkpoints/qwen_v1_cap256/` and `logs/*_v1_cap256.log`. It was superseded because its cap dropped 56% of MentalHealthBench (including about 61% of its safety-term replies) and filtered the test set by reference length (see above).

| Model | Train examples | Dev examples | Test examples | Steps | Training time | Final train loss | Dev loss | Peak GPU memory |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct (v1) | 28,563 | 4,764 | 5,511 | 893 | 2 h 01 min | 1.616 | 1.732 | 20.2 GiB (4 × 8) |

- **Zero-shot outputs:** 5,511 generations at max_new_tokens 128, in `outputs/qwen_v1_cap256/zeroshot_test.jsonl`.
- **Not comparable with v2:** the v1 dev loss was computed on a different dev set (replies ≤ 256 tokens only).

v1 counts (kept, with dropped for a reply over 256 tokens / inputs truncated):

| Dataset | Train | Dev | Test | Held-out |
|---|---|---|---|---|
| ESConv | 12,495 (0 / 362) | 2,641 (0 / 55) | 2,895 (0 / 83) | 376 (0 / 2) |
| PsyCon | 10,149 (0 / 137) | 1,365 (0 / 37) | 1,322 (0 / 8) | 137 (0 / 10) |
| HOPE | 4,410 (8 / 2,195) | 595 (4 / 286) | 1,092 (4 / 513) | 450 (1 / 263) |
| HealthBench-Psych | 336 (29 / 0) | 49 (2 / 0) | 40 (4 / 0) | 11 (3 / 0) |
| MentalHealthBench | 1,173 (1,497 / 41) | 114 (172 / 6) | 162 (155 / 12) | 11 (3 / 0) |
| **Total** | **28,563** | **4,764** | **5,511** | **985** |
