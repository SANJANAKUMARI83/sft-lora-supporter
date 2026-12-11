#!/bin/bash
# 1) wait for Gemma's pipeline to finish (never interrupts it) and fill Gemma's TRAINING.md row;
# 2) Llama: timing test -> zero-shot -> LoRA training (pipeline_v3.sh), fill Llama's row;
# 3) fine-tuned generation on the full test set for every model with an adapter (same decoding as
#    zero-shot) -> outputs/<model>/sft_test.jsonl; 4) BLEU-4 / ROUGE-L -> RESULTS.md.
set -u
cd /mnt/storage/sanjana_/sft
unset HF_TOKEN
export HF_HOME=/mnt/storage/sanjana_/hf_cache CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
PY=".venv/bin/python -B"
log(){ echo "[$(date '+%F %T')] $*"; }
source scripts/gpu_wait.sh

log "waiting for PIPELINE_DONE in logs/pipeline_gemma.log"
until grep -q "PIPELINE_DONE gemma" logs/pipeline_gemma.log; do
  if ! pgrep -f "pipeline_v2.sh gemma" >/dev/null && ! grep -q "PIPELINE_DONE gemma" logs/pipeline_gemma.log; then
    log "Gemma pipeline ended WITHOUT PIPELINE_DONE (see logs/pipeline_gemma.log); continuing with Llama"; break; fi
  sleep 60
done
$PY scripts/fill_training.py gemma

log "Llama pipeline"
if scripts/pipeline_v3.sh llama > logs/pipeline_llama.log 2>&1; then log "Llama pipeline done"; else log "Llama pipeline FAILED (see logs/pipeline_llama.log)"; fi
$PY scripts/fill_training.py llama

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
