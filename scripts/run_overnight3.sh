#!/usr/bin/env bash
# Overnight queue 3 (2026-10-13): starts after queue 2. J6: Bogazici defenses with adaptive attackers.
set -uo pipefail
cd "$(dirname "$0")/.."
export MOUSE_FULL_SPEED=1
LOG=results/phase7/logs
DEADLINE=${DEADLINE:-0815}
until grep -q "queue 2 done" "$LOG/queue.txt" 2>/dev/null; do sleep 30; done
touch "$LOG/RUNNING3"
uv run python -I -c "import ctypes, os, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
while os.path.exists(r'$LOG/RUNNING3'):
    time.sleep(60)" &
run() {
  local name=$1; shift
  if [ "$(date +%H%M)" -ge "$DEADLINE" ]; then echo "$(date +%H:%M) skip $name (deadline)" >> "$LOG/queue.txt"; return; fi
  echo "$(date +%H:%M) start $name" >> "$LOG/queue.txt"
  "$@" > "$LOG/$name.txt" 2>&1
  echo "$(date +%H:%M) end $name exit=$?" >> "$LOG/queue.txt"
}
for s in 1 2 3 4 5; do
  run "j6_seed$s" uv run python -I -W ignore scripts/bogazici_defenses.py --seed $s \
    --defenses uniform_clock:60 canonical_events:1 canonical:1 canonical_dst:1 downsample:4 downsample_low:2
done
echo "$(date +%H:%M) queue 3 done" >> "$LOG/queue.txt"
rm -f "$LOG/RUNNING3"
