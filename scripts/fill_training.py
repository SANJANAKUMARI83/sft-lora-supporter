"""Fill a model's v2 results row (and its status line) in TRAINING.md from checkpoints/<model>/train_summary.json.

usage: python scripts/fill_training.py gemma [llama ...]
Only the row starting with "| <display name> |" in the Results (v2) table and the status bullet are replaced.
"""
import json
import re
import sys

from common import ROOT

NAMES = {"qwen": "Qwen2.5-3B-Instruct", "gemma": "Gemma-3-4B-it", "llama": "Llama-3.2-3B-Instruct"}


def zeroshot_minutes(model):
    f = ROOT / "logs" / f"zeroshot_{model}.log"
    m = re.findall(r"DONE \S+(?: zeroshot_test)?: (\d+) generations in ([\d.]+) min", f.read_text()) if f.exists() else []
    return m[-1] if m else None


def main(models):
    p = ROOT / "TRAINING.md"
    s = p.read_text()
    for model in models:
        f = ROOT / "checkpoints" / model / "train_summary.json"
        if not f.exists():
            print(f"{model}: no train_summary.json; row left as is")
            continue
        t = json.loads(f.read_text())
        name, sec = NAMES[model], t["train_seconds"]
        row = (f"| {name} | {t['train_examples']:,} | {t['steps']} | {sec // 3600} h {sec % 3600 // 60:02d} min ({sec:,} s) | "
               f"{t['train_loss']:.3f} | **{t['dev_loss']:.3f}** | {t['peak_gpu_mem_gib']} GiB "
               f"({t['per_device_batch']} × {t['grad_accum']}) |")
        s, n = re.subn(rf"^\| {re.escape(name)} \|.*$", row, s, count=1, flags=re.M)
        assert n == 1, f"row for {name} not found"
        zs = zeroshot_minutes(model)
        status = f"- **{name}:** v2 done (zero-shot{f' {zs[1]} min' if zs else ''} and training; dev loss {t['dev_loss']:.3f})."
        s = re.sub(rf"^- \*\*{re.escape(name)}:\*\*.*$", status, s, count=1, flags=re.M)
        print(f"{model}: row filled: {row}")
    p.write_text(s)


if __name__ == "__main__":
    main(sys.argv[1:])
