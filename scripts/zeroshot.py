"""Step 2: zero-shot generation on the test set (greedy, max_new_tokens = MAX_NEW_TOKENS = 384).

usage: python scripts/zeroshot.py qwen          zero-shot  -> outputs/<model>/zeroshot_test.jsonl
       python scripts/zeroshot.py qwen --sft    with the LoRA adapter in checkpoints/<model>/
                                                -> outputs/<model>/sft_test.jsonl (same decoding)

Full test set unless the projected time is over 6 h; then (and for every later model/condition) at most
1,000 examples per dataset sampled with seed 42, fixed in data/splits/test_sample_seed42.json.
Output: outputs/<model>/zeroshot_test.jsonl (case_id, turn_index, dataset, input, reference, generation).
Resumable: finished rows are kept in the .partial file.
"""
import json
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import DATA_DIR, MAX_NEW_TOKENS, MODELS, ROOT, ensure_pad

BATCH = 32
LIMIT_H = 6.0
SAMPLE = ROOT / "data" / "splits" / "test_sample_seed42.json"


def key(e):
    return f'{e["case_id"]}#{e["turn_index"]}'


def make_sample(rows):
    by = {}
    for e in rows:
        by.setdefault(e["dataset"], []).append(key(e))
    keep = []
    for d in sorted(by):
        ks = sorted(by[d])
        keep += ks if len(ks) <= 1000 else random.Random(42).sample(ks, 1000)
    SAMPLE.write_text(json.dumps(sorted(keep)))


def main(model, sft=False):
    name = "sft_test" if sft else "zeroshot_test"
    rows = [json.loads(l) for l in open(ROOT / "data" / DATA_DIR[model] / "test.jsonl")]
    if SAMPLE.exists():
        keep = set(json.loads(SAMPLE.read_text()))
        rows = [e for e in rows if key(e) in keep]
        print(f"using fixed sample {SAMPLE.name}: {len(rows)} examples", flush=True)
    out_dir = ROOT / "outputs" / model
    out_dir.mkdir(parents=True, exist_ok=True)
    part = out_dir / f"{name}.jsonl.partial"
    done = {key(json.loads(l)) for l in open(part)} if part.exists() else set()
    todo = sorted([e for e in rows if key(e) not in done], key=lambda e: -e["n_input_tokens"])  # longest first
    print(f"{len(rows)} test examples, {len(done)} already done, {len(todo)} to go", flush=True)

    tok = ensure_pad(AutoTokenizer.from_pretrained(MODELS[model], padding_side="left"))
    m = AutoModelForCausalLM.from_pretrained(MODELS[model], dtype=torch.bfloat16, attn_implementation="sdpa")
    if sft:
        from peft import PeftModel
        adapter = ROOT / "checkpoints" / model
        m = PeftModel.from_pretrained(m, str(adapter)).merge_and_unload()  # LoRA merged into the bf16 weights
        print(f"loaded adapter {adapter}", flush=True)
    m = m.cuda().eval()
    gen_kw = dict(do_sample=False, max_new_tokens=MAX_NEW_TOKENS, temperature=None, top_p=None, top_k=None,
                  repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
    t0 = time.time(); n = 0
    with open(part, "a") as w:
        for i in range(0, len(todo), BATCH):
            b = todo[i:i + BATCH]
            enc = tok([e["input"] for e in b], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                o = m.generate(**enc, **gen_kw)
            texts = tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for e, g in zip(b, texts):
                w.write(json.dumps({"case_id": e["case_id"], "turn_index": e["turn_index"], "dataset": e["dataset"],
                                    "input": e["input"], "reference": e["reference"], "generation": g.strip()},
                                   ensure_ascii=False) + "\n")
            w.flush(); n += len(b)
            el = time.time() - t0
            if i // BATCH == 4 and not SAMPLE.exists() and not sft:  # SFT must cover the same examples as zero-shot
                proj_h = el / n * len(todo) / 3600  # longest inputs first, so this overestimates
                print(f"projected (upper bound) {proj_h:.2f} h for {len(todo)} examples", flush=True)
                if proj_h > LIMIT_H:
                    make_sample(rows)
                    print("over 6 h: wrote fixed seed-42 sample; restart to use it", flush=True)
                    sys.exit(3)
            if (i // BATCH) % 10 == 0:
                print(f"{n}/{len(todo)} done, {el / 60:.1f} min", flush=True)
    order = {key(e): j for j, e in enumerate(rows)}
    final = [e for e in map(json.loads, open(part)) if key(e) in order]
    final.sort(key=lambda e: order[key(e)])
    with open(out_dir / f"{name}.jsonl", "w") as w:
        for e in final:
            w.write(json.dumps(e, ensure_ascii=False) + "\n")
    part.unlink()
    print(f"DONE {model} {name}: {len(final)} generations in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sft="--sft" in sys.argv[2:])
