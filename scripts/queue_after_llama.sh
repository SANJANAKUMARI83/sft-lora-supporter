#!/bin/bash
# Replaces queue_llama_eval.sh after Gemma's first training run ran out of memory in its final dev eval
# (adapter was not saved; see logs/train_gemma_failed_eval_oom.log).
# 1) wait for the running Llama pipeline; fill Llama's TRAINING.md row
# 2) retrain Gemma (timing test and zero-shot already done, so pipeline_v3 goes straight to training); fill its row
# 3) SFT generation for every model with an adapter (same decoding as zero-shot); 4) score -> RESULTS.md
set -u
cd /mnt/storage/sanjana_/sft
unset HF_TOKEN
export HF_HOME=/mnt/storage/sanjana_/hf_cache CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
PY=".venv/bin/python -B"
log(){ echo "[$(date '+%F %T')] $*"; }
source scripts/gpu_wait.sh

log "waiting for the Llama pipeline (pipeline_v3.sh llama) to end"
while pgrep -f "pipeline_v3.sh llama" >/dev/null; do sleep 60; done
log "Llama pipeline ended: $(grep -E 'PIPELINE_DONE|FAILED' logs/pipeline_llama.log | tail -1)"
$PY scripts/fill_training.py llama

log "Gemma retraining"
if BS=2 scripts/pipeline_v3.sh gemma > logs/pipeline_gemma_retrain.log 2>&1; then log "Gemma pipeline done"; else log "Gemma retraining FAILED (see logs/pipeline_gemma_retrain.log)"; fi
$PY scripts/fill_training.py gemma

for m in qwen gemma llama; do
  if [ -f outputs/$m/sft_test.jsonl ]; then log "$m SFT generation already done"; continue; fi
  if [ ! -f checkpoints/$m/adapter_model.safetensors ]; then log "$m: no adapter, skipping SFT generation"; continue; fi
  wait_gpu_free "$m SFT generation"
  log "$m SFT generation"
  if $PY scripts/zeroshot.py $m --sft >> logs/sft_gen_$m.log 2>&1; then grep DONE logs/sft_gen_$m.log | tail -1; else log "$m SFT generation FAILED (see logs/sft_gen_$m.log)"; fi
done

log "scoring"
$PY scripts/score.py > logs/score.log 2>&1 && log "RESULTS.md written" || log "scoring FAILED (see logs/score.log)"
log "ALL_DONE"
