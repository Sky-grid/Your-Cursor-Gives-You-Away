#!/usr/bin/env bash
# Review queue 2 (2026-11-30): C3 (LDA feature groups under defenses) and C2(a) (timing-only attacker), review_lda.py.
# Waits until queue 1 (run_review_queue.sh) has finished, so only one job runs at a time; low priority.
# Smoke tests first; the full runs start only if both smoke tests succeed.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=results/review/logs
mkdir -p "$LOG"
while [ ! -e "$LOG/QUEUE1_DONE" ]; do sleep 60; done
touch "$LOG/RUNNING2"
uv run python -I -c "import ctypes, os, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
while os.path.exists(r'$LOG/RUNNING2'):
    time.sleep(60)" &

run() {  # run NAME CMD...; returns the job's exit code
  local name=$1; shift
  echo "$(date +%H:%M) start $name" >> "$LOG/queue.txt"
  "$@" > "$LOG/$name.txt" 2>&1
  local code=$?
  echo "$(date +%H:%M) end $name exit=$code" >> "$LOG/queue.txt"
  return $code
}
PY="uv run python -I -W ignore"

echo "$(date +%H:%M) review queue 2 start" >> "$LOG/queue.txt"
if run c3_smoke $PY scripts/review_lda.py groups --smoke && run c2a_smoke $PY scripts/review_lda.py intervals --smoke; then
  run c3_groups_findlater $PY scripts/review_lda.py groups --datasets findlater
  run c3_groups_bogazici $PY scripts/review_lda.py groups --datasets bogazici
  run c2a_intervals $PY scripts/review_lda.py intervals
else
  echo "$(date +%H:%M) smoke failed: full C2a/C3 runs skipped" >> "$LOG/queue.txt"
fi
echo "$(date +%H:%M) review queue 2 done" >> "$LOG/queue.txt"
rm -f "$LOG/RUNNING2"
