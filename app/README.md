# Demo app: untrained vs fine-tuned supporter replies

> **Research prototype for internal lab use only. Not for real mental-health support. Contains MentalHealthBench and HOPE data: do not share publicly.**

A Streamlit app for comparing the zero-shot (untrained) and LoRA fine-tuned (SFT) versions of Qwen2.5-3B-Instruct, Gemma-3-4B-it and Llama-3.2-3B-Instruct.

- **Try it live.** Type a conversation as the help-seeker. For each user turn, the selected model generates two replies side by side: one with its LoRA adapter disabled (zero-shot) and one with it enabled (SFT). You pick which reply continues the conversation.
  - "Compare all 3 models" runs the same input through every model in turn. It is slower, because each model is loaded and unloaded one at a time.
  - Decoding defaults to the evaluation settings: greedy, 384 new tokens. Sampling (temperature, top-p) and a system prompt are optional.
  - Prompts are built exactly as in training and evaluation: same chat formatting, Gemma's turn merging, Llama's pinned date, and the input cut from the left to 1,024 tokens.
- **Browse test set** (no GPU needed). The saved test-set generations of all three models in both conditions, next to the real supporter reply, plus the BLEU-4 / ROUGE-L tables. You can filter by dataset and model, search the conversation text, or pick a random example.

## Start and stop (on the server)

```bash
/mnt/storage/sanjana_/sft/app/start_app.sh   # starts in the background; keeps running after you log out
/mnt/storage/sanjana_/sft/app/stop_app.sh    # stops it and frees its GPU memory
```

- **Address.** The app listens on **127.0.0.1:8501** only, so it is not reachable from the network directly.
- **Log.** `/mnt/storage/sanjana_/sft/logs/streamlit.log`.
- **GPU use.** The GPU is shared with other users. The app holds at most **one** model (about 7–10 GB) and loads it only when someone generates or clicks "Load model".
  - It unloads the model after 30 minutes without use, or when someone clicks "Unload (free GPU)".
  - Only one generation runs at a time; other requests wait.
  - If the GPU has too little free memory, loading fails with a message. Try again later.
- **Load time.** The shared disk is slow (about 30 MB/s when the files aren't cached). The first load of a model can take 3–5 minutes; after that, loads take seconds while the weights stay in the server's RAM cache. `start_app.sh` pre-reads all three models into that cache in the background at idle disk priority (this takes about 10–15 minutes after starting).

## Connect from your laptop (SSH port forwarding)

1. On your laptop, open a terminal and keep it open while you use the app:
   ```bash
   ssh -L 8501:localhost:8501 <user>@172.30.1.31
   ```
   (`<user>` is your account on the server.)
2. In your laptop's browser, open **http://localhost:8501**.

If port 8501 is already in use on your laptop, use another local port, for example `ssh -L 8601:localhost:8501 <user>@172.30.1.31`, then open http://localhost:8601.

## Files

- `app.py`: the Streamlit UI (both tabs).
- `backend.py`: model loading and generation. One shared model holder with a GPU lock. The adapter is loaded unmerged with PEFT; zero-shot replies use `model.disable_adapter()`. Prompt formatting is imported from `scripts/common.py`.
- `start_app.sh` / `stop_app.sh`: run Streamlit in the background with `setsid nohup`. The PID is stored in `streamlit.pid`.

The app only reads `data/splits/test.jsonl`, `outputs/<model>/{zeroshot,sft}_test.jsonl`, `outputs/scores.json` and `checkpoints/<model>/`. It writes nothing outside `app/` except its log.
