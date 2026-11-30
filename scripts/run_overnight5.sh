#!/usr/bin/env bash
# Overnight queue 5 (2026-11-26): apply the defense evaluation framework beyond Findlater.
#   B  Buffalo and Bogazici: six more defenses (noise, jitter, smoothing, 8 Hz, 1 Hz, K = 2) with the adaptive neural,
#      FCN and LDA attackers (protection)
#   A  SapiMouse, DFL, Bogazici, Buffalo: trajectory fidelity (preservation L1) and kinematic rho for the scorecard defenses
#   then the long-term scorecards (scripts/scorecard_longterm.py)
# One job at a time at normal priority (MOUSE_FULL_SPEED=1, unattended run approved by the user). No new job starts after
# DEADLINE (HHMM). Progress: results/phase9/logs/queue.txt
set -uo pipefail
cd "$(dirname "$0")/.."
export MOUSE_FULL_SPEED=1
LOG=results/phase9/logs
DEADLINE=${DEADLINE:-0830}
DEFENSES="gauss:16 jitter:40 smooth:400 downsample:8 downsample_low:1 canonical_dst:2"
mkdir -p "$LOG"
touch "$LOG/RUNNING"
# Keep the machine from idle-sleeping while the queue runs (per-process request; no settings change).
uv run python -I -c "import ctypes, os, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
while os.path.exists(r'$LOG/RUNNING'):
    time.sleep(60)" &

run() {  # run NAME CMD...
  local name=$1; shift
  if [ "$(date +%H%M)" -ge "$DEADLINE" ] && [ "$(date +%H%M)" -lt 1800 ]; then
    echo "$(date +%H:%M) skip $name (deadline)" >> "$LOG/queue.txt"; return
  fi
  echo "$(date +%H:%M) start $name" >> "$LOG/queue.txt"
  "$@" > "$LOG/$name.txt" 2>&1
  echo "$(date +%H:%M) end $name exit=$?" >> "$LOG/queue.txt"
}

echo "$(date +%H:%M) queue 5 start" >> "$LOG/queue.txt"
# B1: Buffalo (seed-outer, so a partial run still covers every defense)
for s in 1 2 3 4 5; do
  run "b1_buffalo_seed$s" uv run python -I -W ignore scripts/buffalo.py --seed $s --tag defenses2 --defenses $DEFENSES
done
# B2: Bogazici
for s in 1 2 3 4 5; do
  run "b2_bogazici_seed$s" uv run python -I -W ignore scripts/bogazici_defenses.py --seed $s --tag defenses2 --defenses $DEFENSES
done
# A: preservation on the other datasets
run a_fidelity_multi uv run python -I -W ignore scripts/fidelity_multi.py
# Summary
run summary uv run python -I -W ignore scripts/scorecard_longterm.py
echo "$(date +%H:%M) queue 5 done" >> "$LOG/queue.txt"
rm -f "$LOG/RUNNING"
