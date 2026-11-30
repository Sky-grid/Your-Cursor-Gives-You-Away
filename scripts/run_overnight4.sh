#!/usr/bin/env bash
# Overnight queue 4 (2026-10-13): starts after queue 3. J7: per-session duration normalization.
set -uo pipefail
cd "$(dirname "$0")/.."
export MOUSE_FULL_SPEED=1
LOG=results/phase7/logs
DEADLINE=${DEADLINE:-0815}
until grep -q "queue 3 done" "$LOG/queue.txt" 2>/dev/null; do sleep 30; done
touch "$LOG/RUNNING4"
uv run python -I -c "import ctypes, os, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
while os.path.exists(r'$LOG/RUNNING4'):
    time.sleep(60)" &
if [ "$(date +%H%M)" -ge "$DEADLINE" ]; then
  echo "$(date +%H:%M) skip j7_session_norm (deadline)" >> "$LOG/queue.txt"
else
  echo "$(date +%H:%M) start j7_session_norm" >> "$LOG/queue.txt"
  uv run python -I -W ignore scripts/attr_session_norm.py > "$LOG/j7_session_norm.txt" 2>&1
  echo "$(date +%H:%M) end j7_session_norm exit=$?" >> "$LOG/queue.txt"
fi
echo "$(date +%H:%M) queue 4 done" >> "$LOG/queue.txt"
rm -f "$LOG/RUNNING4"
