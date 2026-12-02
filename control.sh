#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p run
pid=$(cat run/pid 2>/dev/null || true)
alive() { [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null && ps -p "$pid" -o command= | grep -F "$PWD/worker.py" >/dev/null; }
case "${1:-}" in
start)
  if alive; then exit 0; fi
  rm -f run/job.txt run/stop-request.txt run/confirm-request.txt
  printf 'LOADING\nStarting local worker' > run/status.txt
  nohup "$PWD/.venv/bin/python" -u "$PWD/worker.py" > run/worker.log 2>&1 </dev/null &
  pid=$!
  echo "$pid" > run/pid
  lrpid=$(/usr/bin/pgrep -x 'Adobe Lightroom Classic' | head -1 || true)
  if [[ "$lrpid" =~ ^[0-9]+$ ]]; then
    MASKMLX_EXPECT_LIGHTROOM=1 nohup "$PWD/lifecycle" "$PWD" "$pid" "$lrpid" > run/lifecycle.log 2>&1 </dev/null &
  else
    nohup "$PWD/lifecycle" "$PWD" "$pid" > run/lifecycle.log 2>&1 </dev/null &
  fi
  echo "$!" > run/lifecycle-pid
  ;;
stop|shutdown)
  if alive; then
    printf '%s' "$pid" > run/stop-request.tmp
    mv -f run/stop-request.tmp run/stop-request.txt
  else
    rm -f run/pid run/job.txt run/stop-request.txt
    printf 'OFFLINE\nModel stopped' > run/status.txt
  fi
  ;;
*) exit 2;;
esac
