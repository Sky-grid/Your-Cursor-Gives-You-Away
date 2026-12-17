#!/usr/bin/env bash
# Phase 10 coverage gaps (user request 2026-12-05: "1~3번까지 전부 계획에 넣고 순차적으로 돌려").
# The best-preserving defenses of the scorecard that were not yet evaluated outside Findlater, run one after another:
#   0. L1 + kin_rho  K = 4 + 8 Hz on SapiMouse, DFL, Bogazici, Buffalo; session point on the same four datasets
#                    (on Bogazici/Buffalo it repeats tol_fidelity_multi.csv, a check)
#                    scripts/tol_fidelity_multi.py --out gap_fidelity_multi.csv -> results/phase10/gap_fidelity_multi.csv
#   1. K = 4 + 8 Hz (combo:1) on the long-term datasets, splits 1-5 (as the existing long-term runs)
#                    scripts/bogazici_defenses.py / buffalo.py --tag k4d8 -> results/phase7/{bogazici,buffalo}_k4d8_seed*.csv
#   2. SapiMouse risk for 2 Hz (downsample_low:2), K = 4 + 8 Hz (combo:1) and the session point, splits 1-3
#      (as the existing SapiMouse runs): adaptive neural (privacy_free.py --tag p10) and adaptive LDA (sapimouse_lda.py)
#                    -> results/phase2/privacy_free_sapimouse_p10_seed*.csv, privacy_free_lda_sapimouse_p10.csv
#   3. Strong set on 1 Hz (downsample_low:1), Findlater splits 1-5, all five attackers (as the strong2 run of K = 2, 2 Hz)
#                    scripts/adaptive_strong.py --tag down1 -> results/phase2/adaptive_strong_down1_seed*.csv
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
fail=0
step() {  # name, command...
  local name=$1; shift
  echo "$(date +%H:%M) start phase10 gaps $name" >> "$LOG/queue.txt"
  "$@"
  local code=$?
  echo "$(date +%H:%M) end phase10 gaps $name exit=$code" >> "$LOG/queue.txt"
  [ $code -eq 0 ] || fail=1
}
step fidelity sh -c "uv run python -I -W ignore scripts/tol_fidelity_multi.py --datasets sapimouse dfl bogazici buffalo \
  --conditions k4_down8 tol_e0_d0_s0.075 --out gap_fidelity_multi.csv > $L10/gap_fidelity_multi.txt 2>&1"
for s in 1 2 3 4 5; do
  step bogazici_k4d8_seed$s sh -c "uv run python -I -W ignore scripts/bogazici_defenses.py --seed $s --defenses combo:1 \
    --tag k4d8 > $L10/bogazici_k4d8_seed$s.txt 2>&1"
done
for s in 1 2 3 4 5; do
  step buffalo_k4d8_seed$s sh -c "uv run python -I -W ignore scripts/buffalo.py --seed $s --defenses combo:1 \
    --tag k4d8 > $L10/buffalo_k4d8_seed$s.txt 2>&1"
done
for s in 1 2 3; do
  step sapimouse_neural_seed$s sh -c "uv run python -I -W ignore scripts/privacy_free.py --seed $s \
    --conditions downsample_low:2 combo:1 tol_e0_d0_s0.075 --tag p10 > $L10/privacy_free_p10_seed$s.txt 2>&1"
done
step sapimouse_lda sh -c "uv run python -I -W ignore scripts/sapimouse_lda.py --conditions downsample_low:2 combo:1 \
  tol_e0_d0_s0.075 --out privacy_free_lda_sapimouse_p10.csv > $L10/sapimouse_lda_p10.txt 2>&1"
for s in 1 2 3 4 5; do
  step down1_strong_seed$s sh -c "uv run python -I -W ignore scripts/adaptive_strong.py --seed $s \
    --conditions downsample_low:1 --tag down1 > $L10/adaptive_strong_down1_seed$s.txt 2>&1"
done
rm -f "$LOG/RUNNING_P10"
exit $fail
