#!/usr/bin/env bash
# Family rule F4 (Mac, 2026-12-06): a defense is assigned to a risk level only if LDA, CCS SVM, the neural encoder and the
# adaptive FCN (k = 25) were all run. Run 3 of RUN_PROMPT_1206.md: the adaptive CCS 2011 multi-class SVM (new option
# --attackers ccs2011_mcsvm of buffalo.py / bogazici_defenses.py, self-test 2026-12-06) on every row of the long-term
# scorecards: raw, gauss16, jitter40, smooth400, uniform_clock, events_kept, down8, down4, down2, down1, K = 2, K = 1,
# K = 0 (method:strength from scorecard_longterm.NAMES), K = 4 + 8 Hz (combo:1) and the three tolerance points.
# Splits 1-5, CCS only (the other three families exist already):
#   1. Buffalo   scripts/buffalo.py --tag ccs            -> results/phase7/buffalo_ccs_seed{1..5}.csv
#   2. Bogazici  scripts/bogazici_defenses.py --tag ccs  -> results/phase7/bogazici_ccs_seed{1..5}.csv
# Low priority (lowpriority.lower()), no MOUSE_FULL_SPEED. A failed seed is logged and the next one still runs.
# Only aggregate rows are written and printed (CLAUDE.md rule 6).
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
DEF=$(uv run python -I -c "import sys; sys.path.insert(0, 'scripts')
from scorecard_longterm import NAMES
specs = [f'{m}:{s:g}' for (m, s) in NAMES]
specs += ['combo:1', 'tol_e0_d0.2_s0.075', 'tol_e0_d0_s0.075', 'tol_e0_d0.3_s0']
print(' '.join(specs))")
echo "$(date +%H:%M) phase10 ccs defenses: $DEF" >> "$LOG/queue.txt"
fail=0
step() {  # name, command...
  local name=$1; shift
  echo "$(date +%H:%M) start phase10 ccs $name" >> "$LOG/queue.txt"
  "$@"
  local code=$?
  echo "$(date +%H:%M) end phase10 ccs $name exit=$code" >> "$LOG/queue.txt"
  [ $code -eq 0 ] || fail=1
}
for s in 1 2 3 4 5; do
  # shellcheck disable=SC2086
  step buffalo_seed$s sh -c "uv run python -I -W ignore scripts/buffalo.py --seed $s --defenses $DEF \
    --attackers ccs2011_mcsvm --tag ccs > $L10/buffalo_ccs_seed$s.txt 2>&1"
done
for s in 1 2 3 4 5; do
  # shellcheck disable=SC2086
  step bogazici_seed$s sh -c "uv run python -I -W ignore scripts/bogazici_defenses.py --seed $s --defenses $DEF \
    --attackers ccs2011_mcsvm --tag ccs > $L10/bogazici_ccs_seed$s.txt 2>&1"
done
rm -f "$LOG/RUNNING_P10"
exit $fail
