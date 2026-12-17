#!/usr/bin/env bash
# Phase 10 stage 2, long-term datasets (user request 2026-12-05: "Buffalo랑 Bogazici도 돌려줘").
# The three points (main tol_e0_d0.2_s0.075, session tol_e0_d0_s0.075, movement tol_e0_d0.3_s0) on Bogazici and Buffalo,
# splits 1-5 (the splits of the existing long-term runs, so k0 and the other defenses are paired; these datasets
# played no part in choosing the points). Jobs run one after another:
#   1. L1 + kin_rho  scripts/tol_fidelity_multi.py  -> results/phase10/tol_fidelity_multi.csv
#   2. Bogazici      scripts/bogazici_defenses.py --tag tol -> results/phase7/bogazici_tol_seed{1..5}.csv
#   3. Buffalo       scripts/buffalo.py --tag tol           -> results/phase7/buffalo_tol_seed{1..5}.csv
# Low priority (lowpriority.lower()), no MOUSE_FULL_SPEED. A failed step is logged and the next one still runs.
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
POINTS="tol_e0_d0.2_s0.075 tol_e0_d0_s0.075 tol_e0_d0.3_s0"
fail=0
step() {  # name, command...
  local name=$1; shift
  echo "$(date +%H:%M) start phase10 longterm $name" >> "$LOG/queue.txt"
  "$@"
  local code=$?
  echo "$(date +%H:%M) end phase10 longterm $name exit=$code" >> "$LOG/queue.txt"
  [ $code -eq 0 ] || fail=1
}
step fidelity sh -c "uv run python -I -W ignore scripts/tol_fidelity_multi.py > $L10/tol_fidelity_multi.txt 2>&1"
for s in 1 2 3 4 5; do
  # shellcheck disable=SC2086
  step bogazici_seed$s sh -c "uv run python -I -W ignore scripts/bogazici_defenses.py --seed $s --defenses $POINTS \
    --tag tol > $L10/bogazici_tol_seed$s.txt 2>&1"
done
for s in 1 2 3 4 5; do
  # shellcheck disable=SC2086
  step buffalo_seed$s sh -c "uv run python -I -W ignore scripts/buffalo.py --seed $s --defenses $POINTS \
    --tag tol > $L10/buffalo_tol_seed$s.txt 2>&1"
done
rm -f "$LOG/RUNNING_P10"
exit $fail
