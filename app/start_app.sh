#!/bin/bash
# Start the demo app in the background (survives logout), on 127.0.0.1:8501 only.
# Log: sft/logs/streamlit.log   PID: sft/app/streamlit.pid
APP=/mnt/storage/sanjana_/sft/app
LOG=/mnt/storage/sanjana_/sft/logs/streamlit.log
PIDFILE=$APP/streamlit.pid
if [ -f $PIDFILE ] && ps -p "$(cat $PIDFILE)" -o cmd= 2>/dev/null | grep -q streamlit; then
  echo "already running (PID $(cat $PIDFILE)) at http://localhost:8501"; exit 0
fi
unset HF_TOKEN   # invalid token from ~/.bashrc would override $HF_HOME/token
export HF_HOME=/mnt/storage/sanjana_/hf_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
cd $APP
echo "[$(date '+%F %T')] starting streamlit" >> $LOG
setsid nohup /mnt/storage/sanjana_/sft/.venv/bin/streamlit run app.py \
  --server.address 127.0.0.1 --server.port 8501 --server.headless true \
  --browser.gatherUsageStats false --server.fileWatcherType none >> $LOG 2>&1 < /dev/null &
echo $! > $PIDFILE
# Pre-read the three models' weights into the OS file cache at idle disk priority, so the first model load in
# the app does not wait on the slow shared disk (~30 MB/s cold vs GB/s cached). Read-only; safe to interrupt.
( for m in Qwen--Qwen2.5-3B-Instruct google--gemma-3-4b-it meta-llama--Llama-3.2-3B-Instruct; do
    for f in $HF_HOME/hub/models--$m/snapshots/*/*.safetensors; do ionice -c3 nice -n 19 cat "$(readlink -f "$f")" > /dev/null; done
  done; echo "[$(date '+%F %T')] weights pre-read into the file cache" >> $LOG ) > /dev/null 2>&1 < /dev/null &
disown
for i in $(seq 30); do
  curl -s -o /dev/null http://127.0.0.1:8501/_stcore/health && { echo "started (PID $(cat $PIDFILE)): http://localhost:8501 (server-local only; use SSH port forwarding)"; exit 0; }
  sleep 1
done
echo "did not answer on 127.0.0.1:8501 within 30 s; see $LOG"; exit 1
