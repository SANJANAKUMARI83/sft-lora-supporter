#!/bin/bash
# Stop the demo app started by start_app.sh (frees the GPU memory it holds).
PIDFILE=/mnt/storage/sanjana_/sft/app/streamlit.pid
if [ ! -f $PIDFILE ]; then echo "not running (no PID file)"; exit 0; fi
PID=$(cat $PIDFILE)
if ps -p "$PID" -o cmd= 2>/dev/null | grep -q streamlit; then
  kill "$PID"
  for i in $(seq 15); do ps -p "$PID" >/dev/null || break; sleep 1; done
  ps -p "$PID" >/dev/null && { echo "still running after 15 s; sending SIGKILL"; kill -9 "$PID"; }
  echo "stopped (PID $PID)"
else
  echo "PID $PID is not a running streamlit process; nothing to stop"
fi
rm -f $PIDFILE
echo "[$(date '+%F %T')] stopped" >> /mnt/storage/sanjana_/sft/logs/streamlit.log
