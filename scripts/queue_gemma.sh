#!/bin/bash
# GPU queue: wait for the Qwen v2 pipeline to end, then run Gemma (timing test -> zero-shot -> training).
# Gemma's vocabulary is 262k (logits are ~1.7x Qwen's), so it starts at per-device batch 2 x 16 accumulation
# (effective batch 32, same as Qwen).
cd /mnt/storage/sanjana_/sft
log(){ echo "[$(date '+%F %T')] $*"; }
log "waiting for the Qwen v2 pipeline to finish"
while pgrep -f "pipeline.sh qwen" >/dev/null; do sleep 60; done
log "Qwen pipeline ended: $(grep -E 'PIPELINE_DONE|FAILED' logs/pipeline_qwen.log | tail -1)"
BS=2 exec scripts/pipeline_v2.sh gemma
