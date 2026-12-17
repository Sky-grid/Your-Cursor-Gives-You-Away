#!/usr/bin/env bash
# Phase 10 overnight sweep, resumed (2026-12-05). The first run (run_phase10_sweep.sh, tag _sweep) stopped at 02:08
# when the computer was turned off, after calibration, L3 and LDA split 1 for 60 of 76 conditions. This run reads
# tol_canon_summary_sweep.csv and tol_canon_risk_sweep.csv (unchanged), skips what is done and writes only the new rows
# to tol_canon_risk_sweep2.csv. Same grid, same order (LDA for every split first, then the neural encoder).
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=results/review/logs
mkdir -p "$LOG" results/phase10/logs
touch "$LOG/RUNNING_P10"
uv run python -I -c "import ctypes, os, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
while os.path.exists(r'$LOG/RUNNING_P10'):
    time.sleep(60)" &

echo "$(date +%H:%M) start phase10 sweep resume (tol_canon --tag _sweep2 --resume-from _sweep)" >> "$LOG/queue.txt"
uv run python -I -W ignore scripts/tol_canon.py --tag _sweep2 --resume-from _sweep \
  --se 0 1 2 3 4 --sd 0 0.05 0.1 0.2 0.3 --ss 0 0.025 0.05 0.075 0.1 \
  --lda-first --max-risk 999 --seeds 1 2 3 4 5 \
  > results/phase10/logs/tol_canon_sweep2.txt 2>&1
code=$?
echo "$(date +%H:%M) end phase10 sweep resume exit=$code" >> "$LOG/queue.txt"
rm -f "$LOG/RUNNING_P10"
exit $code
