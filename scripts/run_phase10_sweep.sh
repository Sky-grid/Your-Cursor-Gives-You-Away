#!/usr/bin/env bash
# Phase 10 overnight sweep (2026-12-05, user request: "as many cases as possible", run overnight).
# Tolerance canonicalization on Findlater over a wider grid than stage 1:
#   end-point noise se 0-4 px x per-movement log-duration sd 0-0.3 x per-session log-duration ss 0-0.1
#   (5 x 5 x 5 = 125 points, minus the all-zero point = k0). sd 0.4 and 0.6 were left out: a throughput-only
#   count on Pointing windows put every such point outside the 5% tolerance.
# Calibration for every point; L3 and risk only for the points within the tolerance (plus raw and k0).
# Risk: five splits, LDA for every point first, then the neural encoder, so a partial run already has the family that
# sets R on k0-type releases. Approved rules only (R = family maximum); no new decision rule.
# One job, low priority (tol_canon.py calls lowpriority.lower()), no MOUSE_FULL_SPEED.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=results/review/logs
mkdir -p "$LOG" results/phase10/logs
touch "$LOG/RUNNING_P10"
uv run python -I -c "import ctypes, os, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
while os.path.exists(r'$LOG/RUNNING_P10'):
    time.sleep(60)" &

echo "$(date +%H:%M) start phase10 sweep (tol_canon --tag _sweep)" >> "$LOG/queue.txt"
uv run python -I -W ignore scripts/tol_canon.py --tag _sweep \
  --se 0 1 2 3 4 --sd 0 0.05 0.1 0.2 0.3 --ss 0 0.025 0.05 0.075 0.1 \
  --l3-inside-only --lda-first --max-risk 999 --seeds 1 2 3 4 5 \
  > results/phase10/logs/tol_canon_sweep.txt 2>&1
code=$?
echo "$(date +%H:%M) end phase10 sweep exit=$code" >> "$LOG/queue.txt"
rm -f "$LOG/RUNNING_P10"
exit $code
