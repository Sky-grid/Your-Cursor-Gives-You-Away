#!/usr/bin/env bash
# DESKTOP_TODO_1209 D (run only after the user's go-ahead): downsampling at 6 and 7 Hz on the long-term data, to check
# whether K = 4 + 8 Hz is "best" there only because no rate between 4 and 8 Hz was run. Same settings as the Findlater
# mid-rate runs (run_review_queue4.sh: downsample:6, downsample:7). Self-test 2026-12-09 (tag midrateselftest, split 1).
#   1. Buffalo   scripts/buffalo.py --tag midrate, neural fcn lda ccs2011_mcsvm  -> results/phase7/buffalo_midrate_seed{1..5}.csv
#   2. Bogazici  scripts/bogazici_defenses.py --tag midrate, same families       -> results/phase7/bogazici_midrate_seed{1..5}.csv
#   3. L1 and kin_rho: scripts/tol_fidelity_multi.py --datasets bogazici buffalo --conditions down6 down7
#                                                                   -> results/phase10/midrate_fidelity_multi.csv
# Low priority (lowpriority.lower()), no MOUSE_FULL_SPEED. A failed step is logged and the next one still runs.
# Only aggregate rows are written and printed (CLAUDE.md rule 6). Every output name is new (scripts refuse to overwrite).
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
DEF="downsample:6 downsample:7"
ATT="neural fcn lda ccs2011_mcsvm"
echo "$(date +%H:%M) phase10 midrate defenses: $DEF; attackers: $ATT" >> "$LOG/queue.txt"
fail=0
step() {  # name, command...
  local name=$1; shift
  echo "$(date +%H:%M) start phase10 midrate $name" >> "$LOG/queue.txt"
  "$@"
  local code=$?
  echo "$(date +%H:%M) end phase10 midrate $name exit=$code" >> "$LOG/queue.txt"
  [ $code -eq 0 ] || fail=1
}
for s in 1 2 3 4 5; do
  step buffalo_seed$s sh -c "uv run python -I -W ignore scripts/buffalo.py --seed $s --defenses $DEF \
    --attackers $ATT --tag midrate > $L10/buffalo_midrate_seed$s.txt 2>&1"
done
for s in 1 2 3 4 5; do
  step bogazici_seed$s sh -c "uv run python -I -W ignore scripts/bogazici_defenses.py --seed $s --defenses $DEF \
    --attackers $ATT --tag midrate > $L10/bogazici_midrate_seed$s.txt 2>&1"
done
step fidelity sh -c "uv run python -I -W ignore scripts/tol_fidelity_multi.py --datasets bogazici buffalo \
  --conditions down6 down7 --out midrate_fidelity_multi.csv > $L10/midrate_fidelity_multi.txt 2>&1"
rm -f "$LOG/RUNNING_P10"
exit $fail
