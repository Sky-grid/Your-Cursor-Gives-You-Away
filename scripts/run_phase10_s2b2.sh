#!/usr/bin/env bash
# Phase 10 stage 2, part B2 (user request 2026-12-05: "이동별 점 strong set도 돌려줘").
# Strong set on the movement point tol_e0_d0.3_s0, confirmation splits 6-10 (main and session points: run_phase10_s2b.sh).
# Only the adaptive attackers that are not run yet: neural (25 epochs; adds all probe movements) and neural_x2
# (50 epochs; k = 25 and all). The adaptive FCN (k = 25 and all) ran in part A (adaptive_strong_tolfcn_seed*.csv).
# Static attackers are left out: they do not enter R (review_tables.build_card, A4).
#   scripts/adaptive_strong.py --attackers neural neural_x2 --tag tolstrong2 -> results/phase2/adaptive_strong_tolstrong2_seed{6..10}.csv
# Low priority (lowpriority.lower()), no MOUSE_FULL_SPEED. A failed seed is logged and the next one still runs.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=results/review/logs
L10=results/phase10/logs
mkdir -p "$LOG" "$L10"
touch "$LOG/RUNNING_P10"
uv run python -I -c "import ctypes, os, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
while os.path.exists(r'$LOG/RUNNING_P10'):
    time.sleep(60)" &
POINTS="tol_e0_d0.3_s0"
fail=0
step() {  # name, command...
  local name=$1; shift
  echo "$(date +%H:%M) start phase10 s2b2 $name" >> "$LOG/queue.txt"
  "$@"
  local code=$?
  echo "$(date +%H:%M) end phase10 s2b2 $name exit=$code" >> "$LOG/queue.txt"
  [ $code -eq 0 ] || fail=1
}
for s in 6 7 8 9 10; do
  # shellcheck disable=SC2086
  step strong_seed$s sh -c "uv run python -I -W ignore scripts/adaptive_strong.py --seed $s --conditions $POINTS \
    --attackers neural neural_x2 --tag tolstrong2 > $L10/adaptive_strong_tolstrong2_seed$s.txt 2>&1"
done
rm -f "$LOG/RUNNING_P10"
exit $fail
