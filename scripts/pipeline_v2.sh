#!/bin/bash
# Same as pipeline.sh, but the per-device batch can be set with env BS (pipeline.sh was running Qwen when this was made, so it was not edited in place).
# usage: scripts/pipeline.sh <qwen|gemma|llama>
# Waits for model files + data, waits for a GPU with no other processes (check every 30 min, give up
# after 3 h unless the file GPU_SHARE_OK exists), then: 50-step timing test -> zero-shot -> LoRA training.
set -u
M=$1; cd /mnt/storage/sanjana_/sft
unset HF_TOKEN   # invalid token from ~/.bashrc would override $HF_HOME/token
export HF_HOME=/mnt/storage/sanjana_/hf_cache CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
PY=".venv/bin/python -B"
log(){ echo "[$(date '+%F %T')] $*"; }

while pgrep -f "hf download .*$( $PY -c "import sys;sys.path.insert(0,'scripts');from common import MODELS;print(MODELS['$M'])" )" >/dev/null; do sleep 60; done
while [ ! -f data/$M/stats.json ]; do sleep 60; done
log "model files and data ready"

BS=${BS:-4}  # per-device batch (env BS overrides); falls back to 2 (x16 accumulation) if a run fails, e.g. out of memory
start=$(date +%s)
while true; do
  others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  if [ "$others" -eq 0 ]; then log "GPU 0 has no other processes: starting"; break; fi
  if [ -f GPU_SHARE_OK ]; then log "GPU_SHARE_OK present: sharing GPU 0 with $others other process(es)"; break; fi
  waited=$(( $(date +%s) - start ))
  if [ $waited -ge 10800 ]; then log "GPU_WAIT_TIMEOUT: GPU 0 still busy after 3 h"; nvidia-smi; exit 2; fi
  log "GPU 0 busy ($others other process(es)); next check in 30 min"
  for i in $(seq 180); do sleep 10; [ -f GPU_SHARE_OK ] && break; done
done
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

if grep -q TIMING logs/timing_$M.log 2>/dev/null; then log "timing test already done"; else
  log "timing test (50 steps, per-device batch $BS)"
  $PY scripts/train_lora.py $M --max_steps 50 --per_device_batch $BS > logs/timing_$M.log 2>&1 || {
    log "timing test failed at per-device batch $BS; retrying with 2 (effective batch stays 32)"; BS=2
    $PY scripts/train_lora.py $M --max_steps 50 --per_device_batch $BS > logs/timing_$M.log 2>&1 || { log "timing test FAILED"; exit 1; }; }
fi
grep TIMING logs/timing_$M.log

if [ -f outputs/$M/zeroshot_test.jsonl ]; then log "zero-shot already done"; else
log "zero-shot (resumes from outputs/$M/zeroshot_test.jsonl.partial if present)"
$PY scripts/zeroshot.py $M >> logs/zeroshot_$M.log 2>&1; rc=$?
if [ $rc -eq 3 ]; then $PY scripts/zeroshot.py $M >> logs/zeroshot_$M.log 2>&1; rc=$?; fi
[ $rc -eq 0 ] || { log "zero-shot FAILED"; exit 1; }
grep -E "projected|DONE" logs/zeroshot_$M.log
fi

log "LoRA training"
$PY scripts/train_lora.py $M --per_device_batch $BS > logs/train_$M.log 2>&1 || {
  [ $BS -gt 2 ] || { log "training FAILED"; exit 1; }
  mv logs/train_$M.log logs/train_${M}_failed_bs$BS.log; log "training failed at per-device batch $BS (see logs/train_${M}_failed_bs$BS.log); retrying with 2"; BS=2
  $PY scripts/train_lora.py $M --per_device_batch $BS > logs/train_$M.log 2>&1 || { log "training FAILED"; exit 1; }; }
grep DONE logs/train_$M.log
log "PIPELINE_DONE $M"
