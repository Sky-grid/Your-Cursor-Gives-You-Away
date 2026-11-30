#!/usr/bin/env bash
# Overnight queue (2026-10-13): Buffalo long-term linkage, multi-dataset attacker, Buffalo defenses.
# One job at a time at normal priority (MOUSE_FULL_SPEED=1). No new job starts after DEADLINE (HHMM),
# so the computer is free by the morning. Progress: results/phase7/logs/queue.txt
set -uo pipefail
cd "$(dirname "$0")/.."
export MOUSE_FULL_SPEED=1
LOG=results/phase7/logs
DEADLINE=${DEADLINE:-0815}
mkdir -p "$LOG"
touch "$LOG/RUNNING"
# Keep the machine from idle-sleeping while the queue runs (per-process request; no settings change).
uv run python -I -c "import ctypes, os, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
while os.path.exists(r'$LOG/RUNNING'):
    time.sleep(60)" &

run() {  # run NAME CMD...
  local name=$1; shift
  if [ "$(date +%H%M)" -ge "$DEADLINE" ]; then
    echo "$(date +%H:%M) skip $name (deadline)" >> "$LOG/queue.txt"; return
  fi
  echo "$(date +%H:%M) start $name" >> "$LOG/queue.txt"
  "$@" > "$LOG/$name.txt" 2>&1
  echo "$(date +%H:%M) end $name exit=$?" >> "$LOG/queue.txt"
}

# J1: Buffalo raw long-term linkage, seeds 2-5 (seed 1 already run)
for s in 2 3 4 5; do run "j1_seed$s" uv run python -I -W ignore scripts/buffalo.py --seed $s --tag raw; done
# J3: attacker trained on several datasets
for s in 1 2 3 4 5; do run "j3_seed$s" uv run python -I -W ignore scripts/multi_train.py --seed $s; done
# J2: Buffalo defenses with adaptive attackers (seed-outer, so a partial run still covers every defense)
for s in 1 2 3 4 5; do
  run "j2_seed$s" uv run python -I -W ignore scripts/buffalo.py --seed $s --tag defenses \
    --defenses uniform_clock:60 canonical_events:1 canonical:1 canonical_dst:1 downsample:4 downsample_low:2
done
echo "$(date +%H:%M) queue done" >> "$LOG/queue.txt"
rm -f "$LOG/RUNNING"
