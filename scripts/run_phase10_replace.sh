#!/usr/bin/env bash
# Phase 10 replacement round (user request 2026-12-05: "대체해서 돌려봐"). The procedure is fixed in
# scripts/phase10_reselect.py before any result is seen: tolerance rechecked on selection splits 1-5 for every sweep
# point, the approved selection rule re-applied to the points within 5% on all five, and the new points measured with
# k0 on confirmation splits 6-10 with the tolerance rechecked again (--tp-check). One replacement round only.
# Jobs run one after another, low priority (lowpriority.lower()), no MOUSE_FULL_SPEED.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=results/review/logs
mkdir -p "$LOG" results/phase10/logs
touch "$LOG/RUNNING_P10"
uv run python -I -c "import ctypes, os, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
while os.path.exists(r'$LOG/RUNNING_P10'):
    time.sleep(60)" &

echo "$(date +%H:%M) start phase10 replacement: tolerance recheck on splits 1-5 + reselect" >> "$LOG/queue.txt"
uv run python -I -W ignore scripts/phase10_reselect.py > results/phase10/logs/phase10_reselect.txt 2>&1
code=$?
echo "$(date +%H:%M) end phase10 reselect exit=$code" >> "$LOG/queue.txt"
if [ $code -ne 0 ]; then rm -f "$LOG/RUNNING_P10"; exit $code; fi

POINTS=$(sed -n 's/^to confirm: //p' results/phase10/logs/phase10_reselect.txt)
if [ -z "$POINTS" ]; then
  echo "$(date +%H:%M) phase10 replacement: no new point to confirm" >> "$LOG/queue.txt"
  rm -f "$LOG/RUNNING_P10"; exit 0
fi
echo "$(date +%H:%M) start phase10 confirmation round 2 (tol_canon --tag _confirm2 --seeds 6-10: $POINTS)" >> "$LOG/queue.txt"
# shellcheck disable=SC2086
uv run python -I -W ignore scripts/tol_canon.py --tag _confirm2 --seeds 6 7 8 9 10 --tp-check --lda-first \
  --se 0 1 2 3 4 --sd 0 0.05 0.1 0.2 0.3 --ss 0 0.025 0.05 0.075 0.1 \
  --risk-only $POINTS \
  > results/phase10/logs/tol_canon_confirm2.txt 2>&1
code=$?
echo "$(date +%H:%M) end phase10 confirmation round 2 exit=$code" >> "$LOG/queue.txt"
rm -f "$LOG/RUNNING_P10"
exit $code
