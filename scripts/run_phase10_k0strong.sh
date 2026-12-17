#!/usr/bin/env bash
# Phase 10 hand-off gap (user request 2026-12-06: "응 K=0 보충부터 돌려줘").
# Strong set on k0, confirmation splits 6-10, so that k0 has every attacker family on the same splits as the three
# tolerance points (results/phase10/HANDOFF_ANSWERS_1206.md, section 6). Only the adaptive attackers not run yet on
# these splits: neural (25 epochs; adds all probe movements) and neural_x2 (50 epochs; k = 25 and all). The adaptive
# FCN (k = 25 and all) ran in part A (adaptive_strong_tolfcn_seed*.csv). Static attackers are left out: they do not
# enter R (review_tables.build_card, A4). Same call as run_phase10_s2b2.sh with k0 (canonical:1) as the condition.
#   scripts/adaptive_strong.py --attackers neural neural_x2 --tag k0strong -> results/phase2/adaptive_strong_k0strong_seed{6..10}.csv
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
fail=0
step() {  # name, command...
  local name=$1; shift
  echo "$(date +%H:%M) start phase10 k0strong $name" >> "$LOG/queue.txt"
  "$@"
  local code=$?
  echo "$(date +%H:%M) end phase10 k0strong $name exit=$code" >> "$LOG/queue.txt"
  [ $code -eq 0 ] || fail=1
}
for s in 6 7 8 9 10; do
  step strong_seed$s sh -c "uv run python -I -W ignore scripts/adaptive_strong.py --seed $s --conditions canonical:1 \
    --attackers neural neural_x2 --tag k0strong > $L10/adaptive_strong_k0strong_seed$s.txt 2>&1"
done
rm -f "$LOG/RUNNING_P10"
exit $fail
