#!/usr/bin/env bash
# Review queue 3 (2026-12-01): D8, the strong attack set on the combination defense K = 4 + 8 Hz
# (anonymize.combo index 1), approved by the user. adaptive_strong.py --conditions combo:1 --tag k4d8.
# One job at a time at low priority (the script calls lowpriority.lower()); no MOUSE_FULL_SPEED.
# Smoke test first; the five splits run only if it succeeds.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=results/review/logs
mkdir -p "$LOG"
touch "$LOG/RUNNING3"
uv run python -I -c "import ctypes, os, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
while os.path.exists(r'$LOG/RUNNING3'):
    time.sleep(60)" &

run() {  # run NAME CMD...; returns the job's exit code
  local name=$1; shift
  echo "$(date +%H:%M) start $name" >> "$LOG/queue.txt"
  "$@" > "$LOG/$name.txt" 2>&1
  local code=$?
  echo "$(date +%H:%M) end $name exit=$code" >> "$LOG/queue.txt"
  return $code
}
PY="uv run python -I -W ignore"

echo "$(date +%H:%M) review queue 3 start (D8)" >> "$LOG/queue.txt"
if run d8_smoke $PY scripts/adaptive_strong.py --smoke --conditions combo:1 --tag k4d8; then
  for s in 1 2 3 4 5; do run "d8_k4d8_seed$s" $PY scripts/adaptive_strong.py --seed $s --conditions combo:1 --tag k4d8; done
else
  echo "$(date +%H:%M) smoke failed: D8 full runs skipped" >> "$LOG/queue.txt"
fi
echo "$(date +%H:%M) review queue 3 done" >> "$LOG/queue.txt"
rm -f "$LOG/RUNNING3"
