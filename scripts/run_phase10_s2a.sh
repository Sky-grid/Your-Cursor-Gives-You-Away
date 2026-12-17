#!/usr/bin/env bash
# Phase 10 stage 2, part A (user request 2026-12-05: "CCS·FCN이랑 L1·L2부터 돌려줘").
# Points: tol_e0_d0.2_s0.075 (main), tol_e0_d0_s0.075 (session), tol_e0_d0.3_s0 (movement), with k0, on the
# confirmation splits 6-10 (approved rule; results/phase10/PHASE10_REPLACE_SUMMARY.md). Jobs run one after another:
#   1. L1/L2      scripts/tol_fidelity.py           -> results/phase10/tol_fidelity.csv
#   2. CCS (+LDA) scripts/adaptive_lda_ccs.py        -> results/phase2/adaptive_lda_ccs_tol.csv
#   3. FCN        scripts/adaptive_strong.py --attackers fcn --tag tolfcn -> results/phase2/adaptive_strong_tolfcn_seed{6..10}.csv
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
  echo "$(date +%H:%M) start phase10 s2a $name" >> "$LOG/queue.txt"
  "$@"
  local code=$?
  echo "$(date +%H:%M) end phase10 s2a $name exit=$code" >> "$LOG/queue.txt"
  [ $code -eq 0 ] || fail=1
}
step fidelity sh -c "uv run python -I -W ignore scripts/tol_fidelity.py > $L10/tol_fidelity.txt 2>&1"
# shellcheck disable=SC2086
step ccs sh -c "uv run python -I -W ignore scripts/adaptive_lda_ccs.py --seeds 6 7 8 9 10 --conditions k0 $POINTS \
  --out adaptive_lda_ccs_tol.csv > $L10/adaptive_lda_ccs_tol.txt 2>&1"
for s in 6 7 8 9 10; do
  step fcn_seed$s sh -c "uv run python -I -W ignore scripts/adaptive_strong.py --seed $s --conditions canonical:1 $POINTS \
    --attackers fcn --tag tolfcn > $L10/adaptive_strong_tolfcn_seed$s.txt 2>&1"
done
rm -f "$LOG/RUNNING_P10"
exit $fail
