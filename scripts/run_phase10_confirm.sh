#!/usr/bin/env bash
# Phase 10 stage 2, confirmation splits (2026-12-05). Point-selection rule approved by the user on 2026-12-05
# (results/phase10/PHASE10_SWEEP_SUMMARY.md): on splits 1-5 of the overnight sweep, take the lowest-R point within the
# tolerance (tol_e1_d0.3_s0.05) and two single-lever points chosen from calibration only, the largest in-tolerance
# session-level duration scale (tol_e0_d0_s0.1) and per-movement duration noise (tol_e0_d0.3_s0). Measure them with k0
# on new splits 6-10 that were not used for selection (Cawley & Talbot 2010; Varma & Simon 2006), and recheck the 5%
# throughput tolerance on the release of every split (--tp-check); a point over 5% on any split is dropped and reported.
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

echo "$(date +%H:%M) start phase10 confirmation splits (tol_canon --tag _confirm --seeds 6-10)" >> "$LOG/queue.txt"
uv run python -I -W ignore scripts/tol_canon.py --tag _confirm --seeds 6 7 8 9 10 --tp-check --lda-first \
  --se 0 1 2 3 4 --sd 0 0.05 0.1 0.2 0.3 --ss 0 0.025 0.05 0.075 0.1 \
  --risk-only tol_e1_d0.3_s0.05 tol_e0_d0_s0.1 tol_e0_d0.3_s0 \
  > results/phase10/logs/tol_canon_confirm.txt 2>&1
code=$?
echo "$(date +%H:%M) end phase10 confirmation splits exit=$code" >> "$LOG/queue.txt"
rm -f "$LOG/RUNNING_P10"
exit $code
