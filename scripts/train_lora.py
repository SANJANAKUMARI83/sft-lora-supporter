"""Step 3: LoRA SFT on data/<model>/train.jsonl; dev loss at the end; save only the final adapter.

usage: python scripts/train_lora.py qwen [--max_steps 50]   (--max_steps: timing test, nothing saved)
"""
import argparse
import json
import math
import time

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from common import DATA_DIR, MODELS, ROOT, ensure_pad

EFFECTIVE_BATCH = 32
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load(path):
    ids, labels = [], []
    for line in open(path):
        e = json.loads(line)
        ids.append(e["prompt_ids"] + e["target_ids"])
        labels.append([-100] * len(e["prompt_ids"]) + e["target_ids"])
    return Dataset.from_dict({"input_ids": ids, "labels": labels})


def collate(pad_id):
    def f(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"]); lab[i, :k] = torch.tensor(b["labels"]); att[i, :k] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--per_device_batch", type=int, default=4)
    a = ap.parse_args()
    timing = a.max_steps > 0
    name = MODELS[a.model]
    data = ROOT / "data" / DATA_DIR[a.model]
    tok = ensure_pad(AutoTokenizer.from_pretrained(name))
    train = load(data / "train.jsonl")
    dev = load(data / "dev.jsonl")
    print(f"train {len(train)}  dev {len(dev)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa")
    target = PROJ
    if a.model == "gemma":  # text only: LoRA on language-model layers; vision tower stays frozen
        target = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=target,
                                             bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    lora = [n for n, _ in model.named_modules() if n.endswith("lora_A")]
    print(f"loaded as {type(model.get_base_model()).__name__}; LoRA modules: {len(lora)} "
          f"(language_model: {sum('language_model' in n for n in lora)}, vision: {sum('vision' in n for n in lora)})", flush=True)
    trainable_vision = [n for n, p in model.named_parameters() if p.requires_grad and ("vision" in n or "multi_modal_projector" in n)]
    assert not trainable_vision, trainable_vision[:3]

    accum = EFFECTIVE_BATCH // a.per_device_batch
    out = ROOT / "checkpoints" / a.model
    args = TrainingArguments(
        output_dir=str(ROOT / "logs" / f"trainer_{a.model}{'_timing' if timing else ''}"),
        per_device_train_batch_size=a.per_device_batch, gradient_accumulation_steps=accum,
        per_device_eval_batch_size=a.per_device_batch, learning_rate=2e-4, num_train_epochs=1, max_steps=a.max_steps,
        lr_scheduler_type="cosine", warmup_steps=0.03, weight_decay=0.0, max_grad_norm=1.0,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="no", eval_strategy="no", logging_steps=10, logging_first_step=True,
        report_to="none", remove_unused_columns=False, dataloader_num_workers=2, seed=42,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train, data_collator=collate(tok.pad_token_id))
    t0 = time.time()
    res = trainer.train()
    dt = time.time() - t0
    steps = res.global_step
    if timing:
        full_steps = math.ceil(len(train) / EFFECTIVE_BATCH)
        print(f"TIMING {a.model}: {steps} steps in {dt:.0f}s = {dt / steps:.1f} s/step; "
              f"full epoch {full_steps} steps -> est {full_steps * dt / steps / 3600:.2f} h "
              f"(peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)", flush=True)
        return
    model.save_pretrained(str(out))  # save first: an eval failure must not lose the trained adapter
    print(f"saved adapter to {out}", flush=True)
    try:
        ev = trainer.evaluate(eval_dataset=dev)
    except torch.OutOfMemoryError:
        print("dev eval out of memory; retrying with eval batch 1", flush=True)
        torch.cuda.empty_cache()
        trainer.args.per_device_eval_batch_size = 1
        ev = trainer.evaluate(eval_dataset=dev)
    summary = {"model": name, "train_examples": len(train), "dev_examples": len(dev), "steps": steps,
               "train_seconds": round(dt), "train_loss": res.training_loss, "dev_loss": ev["eval_loss"],
               "per_device_batch": a.per_device_batch, "grad_accum": accum,
               "peak_gpu_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
               "gpu": torch.cuda.get_device_name(0)}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print("DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
