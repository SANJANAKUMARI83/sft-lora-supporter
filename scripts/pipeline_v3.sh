#!/bin/bash
# usage: scripts/pipeline_v3.sh <model>    (BS env = starting per-device batch, default 4)
# Like pipeline_v2.sh, but each GPU stage waits for a GPU with no other users' processes (gpu_wait.sh).
# Stages: 50-step timing test -> zero-shot (full test set) -> LoRA training. Finished stages are skipped.
set -u
M=$1; cd /mnt/storage/sanjana_/sft
unset HF_TOKEN   # invalid token from ~/.bashrc would override $HF_HOME/token
export HF_HOME=/mnt/storage/sanjana_/hf_cache CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
PY=".venv/bin/python -B"
log(){ echo "[$(date '+%F %T')] $*"; }
source scripts/gpu_wait.sh
BS=${BS:-4}

while [ ! -f data/$M/stats.json ]; do sleep 60; done
log "data ready"

if grep -q TIMING logs/timing_$M.log 2>/dev/null; then log "timing test already done"; else
  wait_gpu_free "timing test"
  log "timing test (50 steps, per-device batch $BS)"
  $PY scripts/train_lora.py $M --max_steps 50 --per_device_batch $BS > logs/timing_$M.log 2>&1 || {
    log "timing test failed at per-device batch $BS; retrying with 2 (effective batch stays 32)"; BS=2
    $PY scripts/train_lora.py $M --max_steps 50 --per_device_batch $BS > logs/timing_$M.log 2>&1 || { log "timing test FAILED"; exit 1; }; }
fi
grep TIMING logs/timing_$M.log

if [ -f outputs/$M/zeroshot_test.jsonl ]; then log "zero-shot already done"; else
  wait_gpu_free "zero-shot"
  log "zero-shot (resumes from outputs/$M/zeroshot_test.jsonl.partial if present)"
  $PY scripts/zeroshot.py $M >> logs/zeroshot_$M.log 2>&1; rc=$?
  if [ $rc -eq 3 ]; then $PY scripts/zeroshot.py $M >> logs/zeroshot_$M.log 2>&1; rc=$?; fi
  [ $rc -eq 0 ] || { log "zero-shot FAILED"; exit 1; }
  grep -E "projected|DONE" logs/zeroshot_$M.log
fi

if [ -f checkpoints/$M/train_summary.json ]; then log "training already done"; else
  wait_gpu_free "training"
  log "LoRA training (per-device batch $BS)"
  $PY scripts/train_lora.py $M --per_device_batch $BS > logs/train_$M.log 2>&1 || {
    [ $BS -gt 2 ] || { log "training FAILED"; exit 1; }
    mv logs/train_$M.log logs/train_${M}_failed_bs$BS.log; log "training failed at per-device batch $BS (see logs/train_${M}_failed_bs$BS.log); retrying with 2"; BS=2
    $PY scripts/train_lora.py $M --per_device_batch $BS > logs/train_$M.log 2>&1 || { log "training FAILED"; exit 1; }; }
  grep DONE logs/train_$M.log
fi
log "PIPELINE_DONE $M"
