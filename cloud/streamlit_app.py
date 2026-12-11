"""Streamlit Community Cloud demo: zero-shot vs LoRA fine-tuned supporter replies (browse only, no GPU).

Shows the test-set scores for all datasets and lets you browse ESConv test examples with the replies
of Qwen2.5-3B, Gemma-3-4B and Llama-3.2-3B, before and after fine-tuning. Live generation needs a GPU
and runs only on the lab server.
"""
import gzip
import json
import random
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent / "data"
MODELS = {"qwen": "Qwen2.5-3B-Instruct", "gemma": "Gemma-3-4B-it", "llama": "Llama-3.2-3B-Instruct"}
CONDS = {"zeroshot": "Untrained (zero-shot)", "sft": "Fine-tuned (SFT)"}
SCORE_DATASETS = ["ESConv", "PsyCon", "HOPE", "HealthBench-Psych", "MentalHealthBench", "Overall"]

st.set_page_config(page_title="SFT supporter replies: zero-shot vs fine-tuned", layout="wide")
st.warning("Research prototype for internal lab use only. Not for real mental-health support. "
           "If you are in crisis, contact local emergency services or a crisis line.", icon="⚠️")
st.title("Supporter replies: untrained vs LoRA fine-tuned")
st.caption("Three small instruct models fine-tuned with LoRA to write the next supporter turn in emotional-support "
           "conversations. This cloud demo is browse-only: **live generation runs only on the lab server** (it needs a GPU).")


@st.cache_data
def load_examples():
    with gzip.open(DATA / "examples.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@st.cache_data
def load_scores():
    return json.loads((DATA / "scores.json").read_text())


def score_table(scores, models, metric):
    rows = []
    for d in SCORE_DATASETS:
        row = {"Dataset": d}
        for m in models:
            for c, cl in (("zeroshot_test", "zero-shot"), ("sft_test", "SFT")):
                v = scores.get(f"{m}|{c}|{d}")
                row[f"{MODELS[m]} {cl}"] = round(v[metric], 2) if v else None
        row["n"] = next((scores[k]["n"] for k in scores if k.endswith(f"|{d}")), None)
        rows.append(row)
    return pd.DataFrame(rows).set_index("Dataset")


tab_scores, tab_browse = st.tabs(["Scores", "Browse ESConv test examples"])

with tab_scores:
    scores = load_scores()
    st.markdown("Full test set: 5,674 supporter turns from five datasets. Greedy decoding, up to 384 new tokens, "
                "the same for zero-shot and fine-tuned. Empty replies count as 0.")
    st.subheader("BLEU-4 (corpus, sacrebleu)")
    st.dataframe(score_table(scores, list(MODELS), "bleu4"), width="stretch")
    st.subheader("ROUGE-L F1 (mean over examples, ×100)")
    st.dataframe(score_table(scores, list(MODELS), "rougeL_f1"), width="stretch")
    st.caption("Scores cover all five datasets. Only ESConv examples can be browsed here: the other datasets' "
               "licences or terms do not allow showing their conversations publicly.")

with tab_browse:
    examples = load_examples()
    c1, c2 = st.columns([2, 3])
    models = c1.multiselect("Models", list(MODELS), default=list(MODELS), format_func=MODELS.get)
    query = c2.text_input("Search the conversation text", "")
    pool = examples
    if query.strip():
        q = query.lower()
        pool = [e for e in examples if any(q in t["content"].lower() for t in e["history"])]
    st.write(f"**{len(pool):,}** of {len(examples):,} ESConv test examples")

    if pool:
        ids = [e["id"] for e in pool]
        by_id = {e["id"]: e for e in pool}
        if st.session_state.get("pick") not in by_id:
            st.session_state.pick = ids[0]

        def pick_random():
            st.session_state.pick = random.choice(ids)

        def label(i):
            h = by_id[i]["history"]
            last = next((t["content"] for t in reversed(h) if t["role"] == "user"), "(supporter speaks first)")
            return f"{i} · {last[:90]}"

        s1, s2 = st.columns([4, 1])
        s2.button("🎲 Random example", on_click=pick_random, width="stretch")
        s1.selectbox("Example", ids, key="pick", format_func=label)
        ex = by_id[st.session_state.pick]

        st.markdown("##### Conversation so far")
        if not ex["history"]:
            st.caption("(the supporter speaks first: empty history)")
        for t in ex["history"]:
            with st.chat_message("user" if t["role"] == "user" else "assistant",
                                 avatar="🧑" if t["role"] == "user" else "💬"):
                st.caption("Help-seeker" if t["role"] == "user" else "Supporter")
                st.markdown(t["content"])
        st.markdown("##### Real supporter reply (reference)")
        with st.container(border=True):
            st.markdown(ex["reference"])
        for m in models:
            st.markdown(f"#### {MODELS[m]}")
            cols = st.columns(2)
            for col, c in zip(cols, CONDS):
                with col:
                    st.markdown(f"**{CONDS[c]}**")
                    text = ex["replies"][m][c]
                    with st.container(border=True):
                        st.markdown(text if text else "_(empty reply)_")

st.divider()
st.caption(
    "Examples: **ESConv** (Liu et al., *Towards Emotional Support Dialog Systems*, ACL 2021; "
    "[GitHub](https://github.com/thu-coai/Emotional-Support-Conversation)), © CoAI Group, Tsinghua University, "
    "licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use only. "
    "Changes: reformatted into one example per supporter turn (test split) and shown next to model-generated replies. "
    "The model replies were generated by Qwen2.5-3B-Instruct, Gemma-3-4B-it and Llama-3.2-3B-Instruct, "
    "each with and without a LoRA adapter.")
