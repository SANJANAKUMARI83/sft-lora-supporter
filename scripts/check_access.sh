#!/bin/bash
# Every 60 min: check Gemma/Llama access with the saved token (never printed). When one opens, download it.
# HF_TOKEN from ~/.bashrc is invalid and would override $HF_HOME/token, so it is unset here.
# A model counts as done only after its download succeeds. Data building/training is started separately.
unset HF_TOKEN
cd /mnt/storage/sanjana_/sft; export HF_HOME=/mnt/storage/sanjana_/hf_cache
declare -A REPO=([gemma]=google/gemma-3-4b-it [llama]=meta-llama/Llama-3.2-3B-Instruct)
declare -A DONE=()
for m in "$@"; do DONE[$m]=1; done   # models already handled elsewhere
while [ ${#DONE[@]} -lt 2 ]; do
  for m in gemma llama; do
    [ -n "${DONE[$m]:-}" ] && continue
    code=$(curl -s -o /dev/null -w '%{http_code}' -L -H "Authorization: Bearer $(cat $HF_HOME/token)" https://huggingface.co/${REPO[$m]}/resolve/main/config.json)
    echo "[$(date '+%F %T')] $m: HTTP $code"
    if [ "$code" = 200 ]; then
      echo "ACCESS_OPEN $m: downloading"
      if .venv/bin/hf download ${REPO[$m]} > logs/download_$m.log 2>&1; then DONE[$m]=1; echo "DOWNLOADED $m"; else echo "DOWNLOAD_FAILED $m (see logs/download_$m.log); retry next hour"; fi
    fi
  done
  [ ${#DONE[@]} -lt 2 ] && sleep 3600
done
echo "[$(date '+%F %T')] all models downloaded; checker exiting"
