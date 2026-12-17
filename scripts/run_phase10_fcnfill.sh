#!/usr/bin/env bash
# Family rule F4 (Mac, 2026-12-06): a defense is assigned to a risk level only if LDA, CCS SVM, the neural encoder and the
# adaptive SapiMouse FCN (k = 25) were all run. Runs 1 and 2 of RUN_PROMPT_1206.md (user approval 2026-12-06,
# "1-3 다 하도록"; on the desktop "md file의 실행 사항만 진행해"): the adaptive FCN on every Findlater scorecard row that
# had three families only. Splits 1-5, adaptive FCN only (k = 25 and all; static FCN not trained when none is absent).
#   1. fcnfill1  K = 2 + 8 Hz, K = 4 + 4 Hz, K = 2 + 4 Hz (combo 2-4, review_tables.COMBO_NAMES) and Fourier 1-term
#                (anonymize.PRIOR["dft1"])  -> results/phase2/adaptive_strong_fcnfill1_seed{1..5}.csv
#   2. fcnfill2  the other 18 settings of anonymize.PRIOR and gauss16, jitter40, smooth400, uniform_clock, blend075,
#                down8, K = 4 (method:strength from results/phase8/scorecard.csv)
#                -> results/phase2/adaptive_strong_fcnfill2_seed{1..5}.csv
#   MouseFaker keeps R = raw (filtering attacker); FCN is run anyway so that the row has all four families.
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
RUN1=$(uv run python -I -c "import sys; sys.path.insert(0, 'scripts')
from anonymize import PRIOR
from review_tables import COMBO_NAMES
combo = {v: k for k, v in COMBO_NAMES.items()}
specs = [f'combo:{combo[n]:g}' for n in ('k2_down8', 'k4_down4', 'k2_down4')]
m, s = PRIOR['dft1']
print(' '.join(specs + [f'{m}:{s:g}']))")
RUN2=$(uv run python -I -c "import sys; sys.path.insert(0, 'scripts')
import pandas as pd
from anonymize import PRIOR
card = pd.read_csv('results/phase8/scorecard.csv').set_index('condition')
names = ['gauss16', 'jitter40', 'smooth400', 'uniform_clock', 'blend075', 'down8', 'k4']
specs = [f'{m}:{s:g}' for n, (m, s) in PRIOR.items() if n != 'dft1']
specs += [f'{card.at[n, \"method\"]}:{float(card.at[n, \"strength\"]):g}' for n in names]
print(' '.join(specs))")
echo "$(date +%H:%M) phase10 fcnfill run1: $RUN1" >> "$LOG/queue.txt"
echo "$(date +%H:%M) phase10 fcnfill run2: $RUN2" >> "$LOG/queue.txt"
fail=0
step() {  # name, command...
  local name=$1; shift
  echo "$(date +%H:%M) start phase10 fcnfill $name" >> "$LOG/queue.txt"
  "$@"
  local code=$?
  echo "$(date +%H:%M) end phase10 fcnfill $name exit=$code" >> "$LOG/queue.txt"
  [ $code -eq 0 ] || fail=1
}
for s in 1 2 3 4 5; do
  # shellcheck disable=SC2086
  step run1_seed$s sh -c "uv run python -I -W ignore scripts/adaptive_strong.py --seed $s --conditions $RUN1 \
    --attackers fcn --tag fcnfill1 > $L10/adaptive_strong_fcnfill1_seed$s.txt 2>&1"
done
for s in 1 2 3 4 5; do
  # shellcheck disable=SC2086
  step run2_seed$s sh -c "uv run python -I -W ignore scripts/adaptive_strong.py --seed $s --conditions $RUN2 \
    --attackers fcn --tag fcnfill2 > $L10/adaptive_strong_fcnfill2_seed$s.txt 2>&1"
done
rm -f "$LOG/RUNNING_P10"
exit $fail
