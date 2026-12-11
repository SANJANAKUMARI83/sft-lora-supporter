# LoRA fine-tuning for next-supporter-response generation

> **Research prototype for internal lab use only. Not for real mental-health support.** The training data (ESConv, PsyCon, HOPE, HealthBench-Psych, MentalHealthBench) is **not** included in this repository. MentalHealthBench and HOPE must not be shared publicly.

This project fine-tunes three small instruct models with LoRA to write the next supporter reply in an emotional-support or mental-health conversation. It compares each fine-tuned model with the same model untrained (zero-shot):

- Qwen2.5-3B-Instruct
- Gemma-3-4B-it
- Llama-3.2-3B-Instruct

**Training.** One example per supporter turn. Splits are by dialogue. LoRA r=16, α=32, dropout 0.05 on all attention and MLP projections. lr 2e-4, 1 epoch, effective batch size 32.

**Results** (full test set, 5,674 turns, greedy decoding with 384 new tokens):

| Model | ROUGE-L F1, zero-shot → fine-tuned | BLEU-4, zero-shot → fine-tuned |
|---|---|---|
| Qwen2.5-3B-Instruct | 11.6 → 22.3 | 1.3 → 7.8 |
| Gemma-3-4B-it | 10.9 → 22.8 | 1.0 → 9.3 |
| Llama-3.2-3B-Instruct | 12.1 → 22.6 | 1.7 → 8.4 |

## Contents

| Path | What it is |
|---|---|
| [`TRAINING.md`](TRAINING.md) | Full record of the run: data rules and why they changed, counts, hyperparameters, per-model formatting, GPU setup, training results, and a superseded first run |
| [`RESULTS.md`](RESULTS.md) | BLEU-4 and ROUGE-L for each model, zero-shot and fine-tuned, per dataset and overall |
| [`scripts/`](scripts) | The pipeline: build splits → format per model → zero-shot generation → LoRA training → fine-tuned generation → scoring |
| [`app/`](app) | Streamlit app for comparing untrained and fine-tuned replies live, and for browsing the test-set outputs (see [`app/README.md`](app/README.md)) |

## Pipeline

```
build_splits.py           dialogue-level train/dev/test/held-out splits, one example per supporter turn
build_sft_data.py <m>     each model's chat format; input left-truncated to 1,024 tokens; train/dev target cap 768
zeroshot.py <m>           greedy generation on the full test set   -> outputs/<m>/zeroshot_test.jsonl
train_lora.py <m>         LoRA SFT; dev loss; final adapter only   -> checkpoints/<m>/
zeroshot.py <m> --sft     same decoding with the adapter          -> outputs/<m>/sft_test.jsonl
score.py                  BLEU-4 and ROUGE-L, empty replies scored 0  -> RESULTS.md
```

The shell scripts in `scripts/` (`pipeline_v3.sh`, `queue_*.sh`) ran these steps in the background on a shared GPU. Paths in the scripts point to the lab server (`/mnt/storage/sanjana_/...`).

Software: Python 3.11, torch 2.15, transformers 5.27, peft 0.22, sacrebleu, rouge-score, and streamlit for the app.

Not in this repository: the input data, the generated outputs, the LoRA adapters and the logs. They stay on the lab server.
## Cloud demo (browse-only)

A lightweight version of the comparison app runs on Streamlit Community Cloud: **<add your app link here>**

- **Scores:** BLEU-4 and ROUGE-L for all three models, zero-shot and fine-tuned, per dataset and overall.
- **Browse:** the 2,895 ESConv test examples. Each shows the conversation, the real supporter reply, and the untrained and fine-tuned replies of Qwen2.5-3B, Gemma-3-4B and Llama-3.2-3B.
- **No live generation:** that needs a GPU and runs only on the lab server (see [`app/README.md`](app/README.md)).
- **Only ESConv examples are shown** (CC BY-NC 4.0, non-commercial; see [`cloud/data/NOTICE.md`](cloud/data/NOTICE.md)). MentalHealthBench, HOPE, PsyCon and HealthBench-Psych examples are left out because their terms don't allow sharing them publicly.

Deploy: on [share.streamlit.io](https://share.streamlit.io), click **Create app**, pick this repo and branch `main`, set the main file path to `cloud/streamlit_app.py`, and choose Python 3.11 under Advanced settings. Dependencies are in `cloud/requirements.txt`.
