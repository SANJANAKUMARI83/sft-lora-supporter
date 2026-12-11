#!/bin/bash
# Safety net for Llama's SFT generation on the shared GPU: once queue_after_llama.sh reaches ALL_DONE, if
# outputs/llama/sft_test.jsonl is missing (generation crashed), resume it from its .partial file (up to 2
# retries) and re-run scoring so RESULTS.md includes Llama.
cd /mnt/storage/sanjana_/sft
unset HF_TOKEN; export HF_HOME=/mnt/storage/sanjana_/hf_cache CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
log(){ echo "[$(date '+%F %T')] $*"; }
until grep -q ALL_DONE logs/queue_after_llama.log; do sleep 60; done
if [ -f outputs/llama/sft_test.jsonl ]; then log "Llama SFT generation completed normally; nothing to do"; exit 0; fi
for i in 1 2; do
  log "Llama SFT generation missing: retry $i (resumes from partial)"
  .venv/bin/python -B scripts/zeroshot.py llama --sft >> logs/sft_gen_llama.log 2>&1 && break
  sleep 120
done
if [ -f outputs/llama/sft_test.jsonl ]; then
  .venv/bin/python -B scripts/score.py > logs/score.log 2>&1 && log "re-scored: RESULTS.md now includes Llama SFT"
else log "Llama SFT generation still FAILED after 2 retries (see logs/sft_gen_llama.log); RESULTS.md lists it as missing"; fi
