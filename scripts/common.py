"""Shared settings: model registry, paths, prompt rendering with left truncation."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", "/mnt/storage/sanjana_/hf_cache")

MODELS = {
    "qwen": "Qwen/Qwen2.5-3B-Instruct",
    "gemma": "google/gemma-3-4b-it",
    "llama": "meta-llama/Llama-3.2-3B-Instruct",
}
DATA_DIR = {m: m for m in MODELS}  # sft/data/<model>/

MAX_LEN = 1024          # max input (prompt) length; truncated from the left
# v2 length rules (2026-12-10). v1 dropped targets > 256 tokens in every split, which removed 56% of
# MentalHealthBench (incl. ~61% of its safety-term replies) and filtered the test set by reference length.
# Cap rule: 512 if it keeps >= 95% of MentalHealthBench and HealthBench-Psych train+dev targets, else 768.
# With the Qwen tokenizer, 512 keeps 90.9% of MentalHealthBench (< 95%), so the cap is 768
# (98.4% MentalHealthBench, 99.8% HealthBench-Psych). The same values are used for every model.
MAX_TARGET = 768        # train/dev only: drop examples whose target alone is longer than this
MAX_NEW_TOKENS = MAX_TARGET // 2   # = 384, generation length for every model and condition
TARGET_CAP_SPLITS = ("train", "dev")  # test and held_out_analysis keep every example
DATASETS = ["ESConv", "PsyCon", "HOPE", "HealthBench-Psych", "MentalHealthBench"]


USER_HEADERS = ["<|im_start|>user\n", "<|start_header_id|>user<|end_header_id|>\n\n", "<start_of_turn>user\n"]


def is_gemma(tok):
    return "gemma" in tok.name_or_path.lower()


def merge_turns(msgs):
    """Gemma needs strictly alternating user/model turns.

    - Consecutive turns with the same role are merged into one, joined by a blank line.
    - All system text (in order) goes at the start of the first user turn, followed by a blank line,
      exactly as Gemma's template does for a leading system message. If the conversation has system
      text but starts with a supporter turn, a user turn holding only the system text is put first.
    Contents are stripped, as the template trims them.
    """
    system = [m["content"].strip() for m in msgs if m["role"] == "system"]
    merged = []
    for m in msgs:
        if m["role"] == "system":
            continue
        text = m["content"].strip()
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1]["content"] += "\n\n" + text
        else:
            merged.append({"role": m["role"], "content": text})
    if system:
        prefix = "\n\n".join(system)
        if merged and merged[0]["role"] == "user":
            merged[0]["content"] = prefix + "\n\n" + merged[0]["content"]
        else:
            merged.insert(0, {"role": "user", "content": prefix})
    return merged


def render_gemma(tok, msgs, add_generation_prompt):
    """Gemma 3 chat format, written out by hand so it also covers histories the template refuses.

    Identical to tok.apply_chat_template on alternating conversations that start with a user turn
    (checked in build_sft_data.py). Two extra cases:
    - history starts with a supporter turn (no system text): the first turn is a model turn;
    - history ends with a supporter turn: the reply to predict continues that same model turn
      (consecutive supporter turns are merged), so the prompt ends inside the open model turn with
      the previous text and a blank line, instead of opening a second model turn.
    """
    assert add_generation_prompt
    merged = merge_turns(msgs)
    s = tok.bos_token
    for i, m in enumerate(merged):
        role = "model" if m["role"] == "assistant" else "user"
        if i == len(merged) - 1 and role == "model":
            s += f"<start_of_turn>model\n{m['content']}\n\n"   # left open: the reply continues it
            return s
        s += f"<start_of_turn>{role}\n{m['content']}<end_of_turn>\n"
    return s + "<start_of_turn>model\n"


# Llama 3.x writes today's date into its system header; pin it (to the template's own fallback) so the
# data does not depend on the build date.
LLAMA_DATE = "26 Jul 2024"


def template_kwargs(tok):
    return {"date_string": LLAMA_DATE} if "llama" in tok.name_or_path.lower() else {}


def ensure_pad(tok):
    """Llama has no pad token: use its reserved right-pad token (padding is always masked out)."""
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    return tok


def render(tok, msgs, add_generation_prompt):
    if is_gemma(tok):
        return render_gemma(tok, msgs, add_generation_prompt)
    kw = template_kwargs(tok)
    if msgs:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt, **kw)
    # Supporter speaks first (empty history): the template's own prefix (e.g. its default system
    # prompt) followed by the assistant header, made by removing a placeholder user turn.
    assert add_generation_prompt
    u = [{"role": "user", "content": "\x00PLACEHOLDER\x00"}]
    closed = tok.apply_chat_template(u, tokenize=False, add_generation_prompt=False, **kw)
    opened = tok.apply_chat_template(u, tokenize=False, add_generation_prompt=True, **kw)
    i = closed.index(u[0]["content"])
    hs = max(closed.rfind(h, 0, i) for h in USER_HEADERS)
    assert hs >= 0
    return closed[:hs] + opened[len(closed):]


def n_tokens(tok, text):
    return len(tok(text, add_special_tokens=False)["input_ids"])


def truncate_left(tok, history, budget):
    """Fit the rendered prompt into `budget` tokens by dropping the oldest turns first.

    System messages from the dataset are always kept. If only the last non-system turn is left and
    it is still too long, its text is cut from the left at the token level.
    Returns (messages, prompt_text, n_prompt_tokens, n_turns_dropped, cut_last_turn).
    """
    msgs = [dict(m) for m in history]
    dropped = 0
    while True:
        text = render(tok, msgs, True)
        n = n_tokens(tok, text)
        if n <= budget:
            return msgs, text, n, dropped, False
        idx = [i for i, m in enumerate(msgs) if m["role"] != "system"]
        if len(idx) > 1:
            msgs.pop(idx[0]); dropped += 1
            continue
        if not idx:
            raise ValueError("system messages alone exceed the budget")
        # one non-system turn left: cut its content from the left
        i = idx[0]
        ids = tok(msgs[i]["content"], add_special_tokens=False)["input_ids"]
        over = n - budget
        msgs[i]["content"] = tok.decode(ids[over + 2:])
        text = render(tok, msgs, True)
        n = n_tokens(tok, text)
        while n > budget:  # decode/encode boundaries can shift a token or two
            ids = tok(msgs[i]["content"], add_special_tokens=False)["input_ids"]
            msgs[i]["content"] = tok.decode(ids[n - budget + 1:])
            text = render(tok, msgs, True); n = n_tokens(tok, text)
        return msgs, text, n, dropped, True
