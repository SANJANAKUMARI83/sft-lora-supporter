"""GPU side of the demo app: one shared model holder (one base model + its LoRA adapter at a time).

Prompts are built with scripts/common.py exactly as in training and evaluation (chat template, Gemma's
alternating-turn merge, Llama's pinned date, left truncation of the input to 1,024 tokens).
"""
import gc
import os
import sys
import threading
import time
from pathlib import Path

os.environ.pop("HF_TOKEN", None)          # ~/.bashrc exports an invalid one; $HF_HOME/token is used instead
os.environ.setdefault("HF_HOME", "/mnt/storage/sanjana_/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # all three models are already in the cache

SFT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SFT / "scripts"))
from common import MAX_LEN, MAX_NEW_TOKENS, MODELS, ensure_pad, truncate_left  # noqa: E402

import torch  # noqa: E402

LABELS = {"qwen": "Qwen2.5-3B-Instruct", "gemma": "Gemma-3-4B-it", "llama": "Llama-3.2-3B-Instruct"}
IDLE_UNLOAD_S = 30 * 60   # free the GPU after 30 min without use


class ModelHolder:
    """Holds at most one base model (with its LoRA adapter, unmerged) on the GPU. Shared by all sessions."""

    def __init__(self):
        self.lock = threading.Lock()   # one GPU user at a time: loading, unloading and generating
        self.key = None
        self.model = None
        self.tok = None
        self.last_used = time.time()
        threading.Thread(target=self._idle_watch, daemon=True).start()

    # ---- loading -------------------------------------------------------------------------------
    def _unload(self):
        self.model = None
        self.tok = None
        self.key = None
        gc.collect()
        torch.cuda.empty_cache()

    def unload(self):
        with self.lock:
            self._unload()

    def _ensure(self, key):
        if self.key == key:
            return 0.0
        t0 = time.time()
        self._unload()                     # free the previous model before loading the next one
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        try:
            tok = ensure_pad(AutoTokenizer.from_pretrained(MODELS[key], padding_side="left"))
            base = AutoModelForCausalLM.from_pretrained(MODELS[key], dtype=torch.bfloat16, attn_implementation="sdpa")
            model = PeftModel.from_pretrained(base, str(SFT / "checkpoints" / key))   # unmerged: can be disabled
            model = model.cuda().eval()
        except torch.OutOfMemoryError:
            self._unload()
            raise RuntimeError("Not enough free GPU memory to load the model right now (the GPU is shared "
                               "with other users' jobs). Try again later.")
        self.model, self.tok, self.key = model, tok, key
        return time.time() - t0

    def load(self, key):
        with self.lock:
            dt = self._ensure(key)
            self.last_used = time.time()
            return dt

    def _idle_watch(self):
        while True:
            time.sleep(60)
            if self.key is not None and time.time() - self.last_used > IDLE_UNLOAD_S and self.lock.acquire(blocking=False):
                try:
                    self._unload()
                finally:
                    self.lock.release()

    # ---- generation ----------------------------------------------------------------------------
    def generate_pair(self, key, messages, decoding, modes=("zeroshot", "sft")):
        """Generate replies for one conversation with the adapter disabled (zero-shot) and enabled (SFT).

        messages: list of {"role": "system"|"user"|"assistant", "content": str}
        Returns {"load_s", "prompt", "n_prompt_tokens", "truncated", mode: {"text", "seconds", "n_tokens"}}.
        """
        with self.lock:
            load_s = self._ensure(key)
            tok, model = self.tok, self.model
            _, prompt, n, dropped, cut = truncate_left(tok, messages, MAX_LEN)
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
            kw = dict(max_new_tokens=int(decoding.get("max_new_tokens", MAX_NEW_TOKENS)), pad_token_id=tok.pad_token_id,
                      repetition_penalty=1.0)
            if decoding.get("sample"):
                kw.update(do_sample=True, temperature=float(decoding["temperature"]), top_p=float(decoding["top_p"]), top_k=0)
            else:   # same as the evaluation: greedy, model defaults for sampling switched off
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            out = {"load_s": load_s, "prompt": prompt, "n_prompt_tokens": n, "truncated": bool(dropped or cut)}
            for mode in modes:
                torch.cuda.synchronize(); t0 = time.time()
                with torch.no_grad():
                    if mode == "zeroshot":
                        with model.disable_adapter():
                            o = model.generate(**enc, **kw)
                    else:
                        o = model.generate(**enc, **kw)
                torch.cuda.synchronize()
                new = o[0, enc["input_ids"].shape[1]:]
                out[mode] = {"text": tok.decode(new, skip_special_tokens=True).strip(),
                             "seconds": time.time() - t0, "n_tokens": int(new.shape[0])}
            self.last_used = time.time()
            return out


def gpu_memory():
    """(free GiB, total GiB, this process's allocated GiB, this process's reserved GiB)"""
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    g = 2 ** 30
    return free / g, total / g, torch.cuda.memory_allocated() / g, torch.cuda.memory_reserved() / g
