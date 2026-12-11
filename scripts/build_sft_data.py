"""Step 1b: per-model SFT data from data/splits/ using the model's chat template.

usage: python scripts/build_sft_data.py qwen

Writes data/<qwen|gemma|llama>/{train,dev}.jsonl (token ids: prompt_ids, target_ids) and
data/<..>/{test,held_out_analysis}.jsonl (rendered prompt text as `input`), plus stats.json.
- target = the supporter turn followed by the template's end-of-turn tokens; loss is on these only.
- train/dev only: examples whose reference text alone is over MAX_TARGET (768) tokens are dropped.
  test and held_out_analysis keep every example, whatever the reference length.
- All splits: the input (rendered prompt) is truncated from the left to at most 1024 tokens, so a
  training sequence is at most 1024 + 768 + end-of-turn tokens.
"""
import collections
import json
import sys

from transformers import AutoTokenizer

from common import DATA_DIR, MAX_LEN, MAX_TARGET, TARGET_CAP_SPLITS, MODELS, ROOT, n_tokens, render, truncate_left


def check_gemma_renderer(tok):
    """render_gemma must equal Gemma's own template wherever the template accepts the conversation:
    merged turns that start with a user turn and end with a user turn (generation prompt opens a new
    model turn). Checked on every train history of that shape."""
    from common import merge_turns
    n = 0
    for line in (ROOT / "data" / "splits" / "train.jsonl").open():
        h = json.loads(line)["history"]
        merged = merge_turns(h)
        if not merged or merged[0]["role"] != "user" or merged[-1]["role"] != "user":
            continue
        want = tok.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)
        assert render(tok, h, True) == want, h
        n += 1
    print(f"gemma renderer matches apply_chat_template on {n} train histories", flush=True)


def main(model):
    tok = AutoTokenizer.from_pretrained(MODELS[model])
    if model == "gemma":
        check_gemma_renderer(tok)
    out = ROOT / "data" / DATA_DIR[model]
    out.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    for split in ["train", "dev", "test", "held_out_analysis"]:
        gen = split in ("test", "held_out_analysis")
        with (ROOT / "data" / "splits" / f"{split}.jsonl").open() as f, (out / f"{split}.jsonl").open("w") as w:
            for line in f:
                e = json.loads(line)
                key = (e["dataset"], split)
                stats[key + ("in",)] += 1
                if split in TARGET_CAP_SPLITS and n_tokens(tok, e["reference"]) > MAX_TARGET:
                    stats[key + ("dropped_long_target",)] += 1
                    continue
                if gen:
                    msgs, text, n, dropped, cut = truncate_left(tok, e["history"], MAX_LEN)
                    rec = {k: e[k] for k in ("case_id", "turn_index", "dataset", "orig_split", "in_sample", "flag_preference")}
                    rec.update(input=text, reference=e["reference"], n_input_tokens=n)
                elif model == "gemma":
                    # the reply always closes the (new or continued) model turn
                    target_ids = tok(e["reference"].strip() + "<end_of_turn>\n", add_special_tokens=False)["input_ids"]
                else:
                    full = render(tok, e["history"] + [{"role": "assistant", "content": e["reference"]}], False)
                    prompt = render(tok, e["history"], True)
                    assert full.startswith(prompt), (e["case_id"], e["turn_index"])
                    target_ids = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
                if not gen:
                    msgs, text, n, dropped, cut = truncate_left(tok, e["history"], MAX_LEN)
                    rec = {k: e[k] for k in ("case_id", "turn_index", "dataset")}
                    rec.update(prompt_ids=tok(text, add_special_tokens=False)["input_ids"], target_ids=target_ids)
                stats[key + ("kept",)] += 1
                if dropped or cut:
                    stats[key + ("input_truncated",)] += 1
                w.write(json.dumps(rec, ensure_ascii=False) + "\n")
    table = {"|".join(k): v for k, v in sorted(stats.items())}
    (out / "stats.json").write_text(json.dumps(table, indent=1))
    splits = ["train", "dev", "test", "held_out_analysis"]
    print(f"{model}: kept examples (dropped target > {MAX_TARGET} tokens [train/dev only] / inputs truncated)")
    print(f"{'dataset':20s}" + "".join(f"{s:>26s}" for s in splits))
    for d in sorted({k[0] for k in stats}):
        print(f"{d:20s}" + "".join(
            f"{stats[(d, s, 'kept')]:>12d} ({stats[(d, s, 'dropped_long_target')]:>4d} / {stats[(d, s, 'input_truncated')]:>4d})" for s in splits))
    print(f"{'TOTAL':20s}" + "".join(f"{sum(v for k, v in stats.items() if k[1] == s and k[2] == 'kept'):>26d}" for s in splits))


if __name__ == "__main__":
    main(sys.argv[1])
