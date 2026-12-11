# sourced by pipeline_v3.sh and queue_llama_eval.sh
# wait_gpu_free: wait until GPU 0 has no processes (from other users/projects). Checks every 60 s, logs every
# 30 min, notes once when it has waited 3 h, and keeps waiting (never kills anything). The file
# ALLOW_GPU_SHARING (not the older GPU_SHARE_OK) lets a run share the GPU instead.
wait_gpu_free() {
  local start=$(date +%s) lastlog=0 warned=0 n
  while true; do
    n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    if [ "$n" -eq 0 ]; then log "GPU 0 has no other processes: starting $1"; break; fi
    if [ -f ALLOW_GPU_SHARING ]; then log "ALLOW_GPU_SHARING present: sharing GPU 0 with $n process(es) for $1"; break; fi
    local w=$(( $(date +%s) - start ))
    if [ $w -ge 10800 ] && [ $warned -eq 0 ]; then log "GPU_WAIT_OVER_3H: GPU 0 still busy after 3 h; still waiting ($1)"; warned=1; fi
    if [ $(( w - lastlog )) -ge 1800 ] || [ $w -lt 60 ]; then
      log "GPU 0 busy ($n other process(es): $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')); waiting for $1"; lastlog=$w; fi
    sleep 60
  done
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
}
