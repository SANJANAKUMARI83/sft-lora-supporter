"""Demo app: compare untrained (zero-shot) and LoRA fine-tuned (SFT) supporter replies for three models.

Run with app/start_app.sh (localhost:8501). Tab 1 generates live on the shared GPU (one model loaded at a
time); Tab 2 browses the saved test-set generations and scores (no GPU).
"""
import json
import random
import time
from pathlib import Path

import pandas as pd
import streamlit as st

import backend
from backend import LABELS, MAX_NEW_TOKENS, ModelHolder, gpu_memory

SFT = Path(__file__).resolve().parent.parent
DATASETS = ["ESConv", "PsyCon", "HOPE", "HealthBench-Psych", "MentalHealthBench"]
KEYS = list(LABELS)
MODE_LABEL = {"zeroshot": "Untrained (zero-shot)", "sft": "Fine-tuned (SFT)"}
BANNER = ("Research prototype for internal lab use only. Not for real mental-health support. "
          "Contains MentalHealthBench and HOPE data: do not share publicly.")

st.set_page_config(page_title="SFT model comparison", layout="wide")


@st.cache_resource
def holder():
    return ModelHolder()   # one per server process, shared by every browser session


# ------------------------------------------------------------------------------------------------
# data for tab 2 (read-only)
@st.cache_data(show_spinner="Loading test-set generations...")
def load_test_set():
    hist = {}
    for line in open(SFT / "data" / "splits" / "test.jsonl"):
        e = json.loads(line)
        hist[(e["case_id"], e["turn_index"])] = {"dataset": e["dataset"], "history": e["history"], "reference": e["reference"]}
    gens, missing = {}, []
    for m in KEYS:
        for cond in ("zeroshot", "sft"):
            f = SFT / "outputs" / m / f"{cond}_test.jsonl"
            if not f.exists():
                missing.append(str(f.relative_to(SFT)))
                continue
            for line in open(f):
                e = json.loads(line)
                gens[(m, cond, e["case_id"], e["turn_index"])] = (e["generation"], e["input"])
    f = SFT / "outputs" / "scores.json"
    scores = json.loads(f.read_text()) if f.exists() else {}
    return hist, gens, scores, missing


def scores_table(scores, models, metric):
    rows = []
    for g in DATASETS + ["Overall"]:
        row = {"Dataset": g}
        for m in models:
            for cond, cl in (("zeroshot_test", "zero-shot"), ("sft_test", "SFT")):
                v = scores.get(f"{m}|{cond}|{g}")
                row[f"{LABELS[m]} {cl}"] = round(v[metric], 2) if v else None
        n = next((scores[k]["n"] for k in scores if k.endswith(f"|{g}")), None)
        row["n"] = n
        rows.append(row)
    return pd.DataFrame(rows).set_index("Dataset")


# ------------------------------------------------------------------------------------------------
st.warning(BANNER, icon="⚠️")
H = holder()

with st.sidebar:
    st.header("Model and decoding")
    model_key = st.selectbox("Model", KEYS, format_func=LABELS.get)
    compare_all = st.checkbox("Compare all 3 models", help="Runs the same input through each model in turn, loading and unloading one at a time.")
    if compare_all:
        st.caption("⏳ Slower: each turn loads and unloads all three models in turn. A load takes a few seconds once the weights are in the server's RAM cache, but several minutes from cold disk (the shared disk reads at ~30 MB/s).")
    sampling = st.radio("Decoding", ["Greedy (as in evaluation)", "Sampling"], index=0) == "Sampling"
    temperature, top_p = 0.7, 0.9
    if sampling:
        temperature = st.slider("Temperature", 0.1, 1.5, 0.7, 0.05)
        top_p = st.slider("Top-p", 0.1, 1.0, 0.9, 0.05)
    max_new = st.number_input("max_new_tokens", 16, 1024, MAX_NEW_TOKENS, 16, help="384 in the evaluation.")
    system_prompt = st.text_area("System prompt (optional)", "",
                                 help="Added as a system message. In the training data only MentalHealthBench had system messages; "
                                      "without one, each model uses its template's default (Qwen's default system prompt, Llama's date header, none for Gemma).")

    st.divider()
    st.subheader("GPU")
    loaded = LABELS.get(H.key, "none")
    st.write(f"Loaded model: **{loaded}**" + (" (adapter attached, unmerged)" if H.key else ""))
    mem = gpu_memory()
    if mem:
        free, total, alloc, reserved = mem
        st.write(f"This app: **{reserved:.1f} GiB** reserved ({alloc:.1f} GiB in use)")
        st.write(f"Whole GPU: {total - free:.1f} / {total:.1f} GiB used, {free:.1f} GiB free")
        st.progress(min(1.0, (total - free) / total))
    c1, c2 = st.columns(2)
    if c1.button("Load model", width="stretch"):
        try:
            with st.spinner(f"Loading {LABELS[model_key]}..."):
                dt = H.load(model_key)
            st.toast(f"{LABELS[model_key]} ready ({dt:.0f} s)")
            st.rerun()
        except RuntimeError as e:
            st.error(str(e))
    if c2.button("Unload (free GPU)", width="stretch"):
        H.unload()
        st.rerun()
    st.caption("The GPU is shared with other users. The model is unloaded automatically after 30 min without use. "
               "First load of a model can take a few minutes (slow shared disk); later loads are much faster.")

decoding = {"sample": sampling, "temperature": temperature, "top_p": top_p, "max_new_tokens": max_new}

tab1, tab2 = st.tabs(["Try it live", "Browse test set"])

# ------------------------------------------------------------------------------------------------
with tab1:
    ss = st.session_state
    ss.setdefault("conv", [])
    ss.setdefault("pending", None)   # {"results": {model: out}, "error": str|None}

    def messages():
        msgs = [{"role": "system", "content": system_prompt.strip()}] if system_prompt.strip() else []
        return msgs + [dict(m) for m in ss.conv]

    def run_generation():
        keys = KEYS if compare_all else [model_key]
        results, errors = {}, []
        for k in keys:
            try:
                with st.spinner(f"{LABELS[k]}: {'loading model and ' if H.key != k else ''}generating both replies..."):
                    results[k] = H.generate_pair(k, messages(), decoding)
            except Exception as e:  # out of memory on the shared GPU, etc.
                errors.append(f"{LABELS[k]}: {e}")
        ss.pending = {"results": results, "errors": errors}

    def choose(text):
        ss.conv.append({"role": "assistant", "content": text})
        ss.pending = None

    top = st.columns([3, 1])
    top[0].caption("Type a message as the help-seeker. Both replies are generated from one copy of the model weights: "
                   "the adapter disabled (zero-shot) and enabled (SFT). Pick the reply that continues the conversation.")
    if top[1].button("Clear conversation", width="stretch"):
        ss.conv, ss.pending = [], None
        st.rerun()

    for m in ss.conv:
        with st.chat_message("user" if m["role"] == "user" else "assistant", avatar="🧑" if m["role"] == "user" else "💬"):
            st.caption("User" if m["role"] == "user" else "Supporter")
            st.markdown(m["content"])

    p = ss.pending
    if p:
        for err in p["errors"]:
            st.error(err)
        for k, out in p["results"].items():
            st.markdown(f"#### {LABELS[k]}")
            info = f"prompt {out['n_prompt_tokens']} tokens" + (" (oldest turns truncated to fit 1,024)" if out["truncated"] else "")
            if out["load_s"]:
                info += f" · model load {out['load_s']:.0f} s"
            st.caption(info)
            cols = st.columns(2)
            for col, mode in zip(cols, ("zeroshot", "sft")):
                with col:
                    r = out[mode]
                    st.markdown(f"**{MODE_LABEL[mode]}**")
                    with st.container(border=True):
                        st.markdown(r["text"] if r["text"] else "_(empty reply)_")
                    st.caption(f"{r['seconds']:.1f} s · {r['n_tokens']} tokens")
                    st.button("Continue with this reply", key=f"use_{k}_{mode}", on_click=choose, args=(r["text"],),
                              width="stretch")
            with st.expander("Exact model input (as in training and evaluation)"):
                st.code(out["prompt"], language=None)
    elif ss.conv and ss.conv[-1]["role"] == "user":
        if st.button("Generate replies"):
            run_generation()
            st.rerun()

    with st.expander("Set up history: add a supporter turn, or a user turn without generating"):
        txt = st.text_area("Turn text", key="hist_text")
        c1, c2 = st.columns(2)
        if c1.button("Add as supporter turn"):
            if txt.strip():
                ss.conv.append({"role": "assistant", "content": txt.strip()}); ss.pending = None
                st.rerun()
        if c2.button("Add as user turn (no generation)"):
            if txt.strip():
                ss.conv.append({"role": "user", "content": txt.strip()}); ss.pending = None
                st.rerun()

    user_msg = st.chat_input("Message as the help-seeker...")
    if user_msg:
        ss.conv.append({"role": "user", "content": user_msg})
        ss.pending = None
        run_generation()
        st.rerun()

# ------------------------------------------------------------------------------------------------
with tab2:
    hist, gens, scores, missing = load_test_set()
    if missing:
        st.info("Not available yet: " + ", ".join(missing))
    f1, f2, f3 = st.columns([1, 2, 2])
    ds = f1.selectbox("Dataset", ["All"] + DATASETS)
    models = f2.multiselect("Models", KEYS, default=KEYS, format_func=LABELS.get)
    query = f3.text_input("Search the conversation text", "")

    if scores:
        st.markdown("**Test-set scores** (full test set, greedy, 384 new tokens; empty replies count as 0)")
        sc1, sc2 = st.columns(2)
        with sc1:
            st.caption("BLEU-4 (corpus)")
            st.dataframe(scores_table(scores, models or KEYS, "bleu4"), width="stretch")
        with sc2:
            st.caption("ROUGE-L F1 (mean ×100)")
            st.dataframe(scores_table(scores, models or KEYS, "rougeL_f1"), width="stretch")

    keys = [k for k, v in hist.items() if ds == "All" or v["dataset"] == ds]
    if query.strip():
        q = query.lower()
        keys = [k for k in keys if any(q in m["content"].lower() for m in hist[k]["history"])]

    def label(k):
        h = hist[k]["history"]
        last = next((m["content"] for m in reversed(h) if m["role"] == "user"), "(no user turn)")
        return f"{hist[k]['dataset']} · {k[0]} turn {k[1]} · {last[:90]}"

    st.write(f"**{len(keys):,}** matching examples")
    if keys:
        if "t2_pick" not in st.session_state or st.session_state.t2_pick not in keys:
            st.session_state.t2_pick = keys[0]

        def pick_random():
            st.session_state.t2_pick = random.choice(keys)

        c1, c2 = st.columns([4, 1])
        c2.button("🎲 Random example", on_click=pick_random, width="stretch")
        c1.selectbox("Example", keys, key="t2_pick", format_func=label)
        k = st.session_state.t2_pick
        ex = hist[k]

        st.markdown("##### Conversation so far")
        if not ex["history"]:
            st.caption("(the supporter speaks first: empty history)")
        for m in ex["history"]:
            role = m["role"]
            with st.chat_message("user" if role == "user" else "assistant", avatar={"user": "🧑", "assistant": "💬"}.get(role, "⚙️")):
                st.caption({"user": "User", "assistant": "Supporter", "system": "System"}[role])
                st.markdown(m["content"])
        st.markdown("##### Real supporter reply (reference)")
        with st.container(border=True):
            st.markdown(ex["reference"])

        for m in models:
            st.markdown(f"#### {LABELS[m]}")
            cols = st.columns(2)
            for col, cond in zip(cols, ("zeroshot", "sft")):
                with col:
                    st.markdown(f"**{MODE_LABEL[cond]}**")
                    g = gens.get((m, cond, k[0], k[1]))
                    with st.container(border=True):
                        st.markdown(("_(empty reply)_" if not g[0] else g[0]) if g else "_(not available)_")
            g = gens.get((m, "zeroshot", k[0], k[1]))
            if g:
                with st.expander(f"Exact {LABELS[m]} input"):
                    st.code(g[1], language=None)
