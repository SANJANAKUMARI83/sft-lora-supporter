"""Step 1a: model-independent dialogue splits and per-supporter-turn examples.

Reads the combined dataset (read-only) and writes data/splits/{train,dev,test,held_out_analysis}.jsonl.
Each line is one example: one supporter turn, with every turn before it as history.

Rules
- Splits are by dialogue. ESConv, PsyCon and HOPE keep their source split; MentalHealthBench and
  HealthBench-Psych (no source split) get an 80/10/10 split per dataset, seed 42.
- Near-duplicates: the dataset has no near_duplicate_of column, so groups are recomputed with
  /home/deepak/sanjana/data/combined/near_duplicates.py (Jaccard of word 5-grams >= 0.8). The first
  member of each group is kept and placed in train; the other members are dropped from every split.
- in_sample = yes or flag_preference = yes: removed from train and dev and written to
  held_out_analysis. Such dialogues whose split is test stay in test (the spec excludes them only from
  train/dev) and are also written to held_out_analysis, with orig_split = test.
- Roles: user -> user, supporter -> assistant, system -> system. The single 'unknown' turn (HOPE) is
  treated as user.
"""
import collections
import importlib.util
import json
import random
import sys
from pathlib import Path

SRC = Path("/home/deepak/sanjana/data/combined/combined_dialogues.jsonl")
NEARDUP = Path("/home/deepak/sanjana/data/combined/near_duplicates.py")
OUT = Path(__file__).resolve().parent.parent / "data" / "splits"
DATASETS = ["ESConv", "PsyCon", "HOPE", "HealthBench-Psych", "MentalHealthBench"]
ROLE = {"user": "user", "supporter": "assistant", "system": "system", "unknown": "user"}

sys.dont_write_bytecode = True  # never write into /home/deepak/sanjana


def load_neardup():
    spec = importlib.util.spec_from_file_location("near_duplicates", NEARDUP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    rows = [json.loads(l) for l in SRC.open()]
    rows = [r for r in rows if r["source_dataset"] in DATASETS]
    groups, _ = load_neardup().groups(rows)
    assert len(groups) == 19, f"expected 19 near-duplicate groups (SUMMARY.md), got {len(groups)}"
    keep_dup = {g[0] for g in groups}
    drop_dup = {c for g in groups for c in g[1:]}

    # split assignment
    split = {}
    for ds in DATASETS:
        drs = [r for r in rows if r["source_dataset"] == ds]
        if all(r["source_split"] for r in drs):
            for r in drs:
                split[r["case_id"]] = r["source_split"]
        else:
            ids = sorted(r["case_id"] for r in drs)
            random.Random(42).shuffle(ids)
            n = len(ids); a = round(0.8 * n); b = a + round(0.1 * n)
            for i, cid in enumerate(ids):
                split[cid] = "train" if i < a else ("dev" if i < b else "test")
    assert set(split.values()) <= {"train", "dev", "test"}

    files = {s: [] for s in ["train", "dev", "test", "held_out_analysis"]}
    dlg_counts = collections.Counter()
    notes = collections.Counter()
    for r in rows:
        cid, ds = r["case_id"], r["source_dataset"]
        orig = split[cid]
        if cid in drop_dup:
            notes[("near_dup_dropped", ds, orig)] += 1
            continue
        s = orig
        if cid in keep_dup and s != "train":
            notes[("near_dup_kept_moved_to_train", ds, orig)] += 1
            s = "train"
        held = r["in_sample"] == "yes" or r["flag_preference"] == "yes"
        targets = []
        if held:
            targets.append("held_out_analysis")
            notes[("held_out", ds, s)] += 1
            if s == "test":
                targets.append("test")
        else:
            targets.append(s)
        turns = json.loads(r["dialogue_json"])
        hist = []
        exs = []
        for t in turns:
            role = ROLE[t["role"]]
            text = t["text"].strip()
            if role == "assistant" and text:
                exs.append({
                    "case_id": cid, "turn_index": t["turn_index"], "dataset": ds,
                    "orig_split": s,
                    "in_sample": r["in_sample"], "flag_preference": r["flag_preference"],
                    "history": [dict(m) for m in hist], "reference": text,
                })
            if text:
                hist.append({"role": role, "content": text})
            elif role == "assistant":
                notes[("empty_supporter_turn_skipped", ds, s)] += 1
        for tgt in targets:
            dlg_counts[(ds, tgt)] += 1
            files[tgt].extend(exs)
        if not exs:
            notes[("dialogue_without_supporter_turn", ds, s)] += 1

    OUT.mkdir(parents=True, exist_ok=True)
    for name, exs in files.items():
        with (OUT / f"{name}.jsonl").open("w") as f:
            for e in exs:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    ex_counts = collections.Counter((e["dataset"], n) for n, exs in files.items() for e in exs)
    summary = {
        "dialogues": {f"{d}|{s}": c for (d, s), c in sorted(dlg_counts.items())},
        "examples": {f"{d}|{s}": c for (d, s), c in sorted(ex_counts.items())},
        "notes": {"|".join(k): v for k, v in sorted(notes.items())},
        "near_dup_groups": groups,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    cols = ["train", "dev", "test", "held_out_analysis"]
    print(f"{'dataset':20s}" + "".join(f"{c:>20s}" for c in cols) + "   (dialogues / examples)")
    for d in DATASETS:
        print(f"{d:20s}" + "".join(f"{dlg_counts[(d,c)]:>9d} /{ex_counts[(d,c)]:>8d} " for c in cols))
    print(f"{'TOTAL':20s}" + "".join(
        f"{sum(dlg_counts[(d,c)] for d in DATASETS):>9d} /{sum(ex_counts[(d,c)] for d in DATASETS):>8d} " for c in cols))
    print("notes:")
    for k, v in sorted(notes.items()):
        print("  ", "|".join(k), v)


if __name__ == "__main__":
    main()
