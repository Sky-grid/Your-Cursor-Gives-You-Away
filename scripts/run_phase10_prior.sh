#!/usr/bin/env bash
# Published protection methods as baselines on Findlater (user approval 2026-12-05: "후보 5개 전부 구현해서 순차적으로
#돌려줘"; candidates and sources: reports/마우스 움직임 보호 선행 연구.md; implementations and levels: anonymize.PRIOR).
#   MouseFaker point insertion (Leiva et al. 2021), kloak-style delay + merge, Leiva & Huang (2015) compression
#   (RSL, RSN, IDT, PBP; TBP = the existing downsample), Fourier truncation of the raw trajectory, constant-speed
#   resampling (Promesse). 19 conditions, splits 1-5, the approved Findlater pipeline (as the combination and mid-rate
#   runs), one job after another:
#   1. L1 + MacKenzie   scripts/fidelity.py --out fidelity_prior.csv            -> results/phase8/fidelity_prior.csv
#   2. L3               scripts/conclusion_fidelity.py --tag prior              -> results/phase8/conclusions_prior.csv
#   3. LDA + CCS        scripts/adaptive_lda_ccs.py --out adaptive_lda_ccs_prior.csv -> results/phase2/
#   4. neural + L2      scripts/privacy_utility.py --configs ... --tag _prior   -> results/phase2/privacy_utility_seed*_prior.csv
# The strong set is not run (as for the other baselines of the scorecard). Low priority, no MOUSE_FULL_SPEED. A failed
# step is logged and the next one still runs.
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
NAMES="mousefaker1 mousefaker16 kloak50 kloak100 kloak200 rsl4 rsl16 rsn4 rsn16 idt4 idt16 pbp4 pbp16 dft6 dft4 dft2 dft1 cspeed2 cspeed16"
CONFIGS=$(uv run python -I -c "import sys; sys.path.insert(0, 'scripts'); from anonymize import PRIOR
print(' '.join(f'{m}:{s:g}' for m, s in PRIOR.values()))")
fail=0
step() {  # name, command...
  local name=$1; shift
  echo "$(date +%H:%M) start phase10 prior $name" >> "$LOG/queue.txt"
  "$@"
  local code=$?
  echo "$(date +%H:%M) end phase10 prior $name exit=$code" >> "$LOG/queue.txt"
  [ $code -eq 0 ] || fail=1
}
echo "$(date +%H:%M) phase10 prior configs: $CONFIGS" >> "$LOG/queue.txt"
# shellcheck disable=SC2086
step fidelity sh -c "uv run python -I -W ignore scripts/fidelity.py --conditions $NAMES --out fidelity_prior.csv \
  > $L10/fidelity_prior.txt 2>&1"
# shellcheck disable=SC2086
step l3 sh -c "uv run python -I -W ignore scripts/conclusion_fidelity.py --conditions $NAMES --tag prior \
  > $L10/conclusions_prior.txt 2>&1"
# shellcheck disable=SC2086
step lda_ccs sh -c "uv run python -I -W ignore scripts/adaptive_lda_ccs.py --seeds 1 2 3 4 5 --conditions $NAMES \
  --out adaptive_lda_ccs_prior.csv > $L10/adaptive_lda_ccs_prior.txt 2>&1"
for s in 1 2 3 4 5; do
  # shellcheck disable=SC2086
  step neural_seed$s sh -c "uv run python -I -W ignore scripts/privacy_utility.py --seed $s --configs $CONFIGS \
    --tag _prior > $L10/privacy_utility_prior_seed$s.txt 2>&1"
done
rm -f "$LOG/RUNNING_P10"
exit $fail
