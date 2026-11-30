#!/usr/bin/env bash
# Review queue (2026-11-30): desktop analyses C1-C9 of review_1130.md (Section VIII review).
# One job at a time at low priority (scripts call lowpriority.lower()); no MOUSE_FULL_SPEED.
# Progress: results/review/logs/queue.txt; per-job output: results/review/logs/<job>.txt
#   C7  sapimouse_lda.py                       adaptive LDA on SapiMouse defenses
#   C4  adaptive_lda_ccs.py / fidelity.py      combination defenses: LDA/CCS risk and L1/MacKenzie preservation
#   C6  device_split.py --save-preds           per-probe predictions, then device_errors.py
#   C9  multi_train.py findlater(_x2)          Findlater-only encoder at 25 and 50 epochs (paired with multi_seed*.csv)
#   C5/C8 bogazici_review.py all               enrolment size 109 vs all; enrol1 vs enrol3 on common probe days
#   C2b adaptive_strong.py pauses              events kept with uniform runs (tau = 50 ms) and mean rate only (inf)
#   C1  adaptive_strong.py strong2             strong attack set on K = 2 and 2 Hz
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=results/review/logs
mkdir -p "$LOG"
touch "$LOG/RUNNING"
uv run python -I -c "import ctypes, os, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
while os.path.exists(r'$LOG/RUNNING'):
    time.sleep(60)" &

run() {  # run NAME CMD...
  local name=$1; shift
  echo "$(date +%H:%M) start $name" >> "$LOG/queue.txt"
  "$@" > "$LOG/$name.txt" 2>&1
  echo "$(date +%H:%M) end $name exit=$?" >> "$LOG/queue.txt"
}
PY="uv run python -I -W ignore"

echo "$(date +%H:%M) review queue start" >> "$LOG/queue.txt"
run c7_sapimouse_lda $PY scripts/sapimouse_lda.py
run c4_lda_ccs_combo $PY scripts/adaptive_lda_ccs.py --conditions k4_down8 k2_down8 k4_down4 k2_down4 --out adaptive_lda_ccs_combo.csv
run c4_fidelity_combo $PY scripts/fidelity.py --conditions k4_down8 k2_down8 k4_down4 k2_down4 --out fidelity_combo.csv
for s in 1 2 3 4 5; do run "c6_device_a1_seed$s" $PY scripts/device_split.py --part a1 --seed $s --save-preds; done
run c6_device_errors $PY scripts/device_errors.py
for s in 1 2 3 4 5; do run "c9_fx2_seed$s" $PY scripts/multi_train.py --seed $s --encoders findlater findlater_x2 --tag fx2; done
for s in 1 2 3 4 5; do run "c5c8_bogazici_seed$s" $PY scripts/bogazici_review.py all --seed $s --sizes 109 400; done
for s in 1 2 3 4 5; do run "c2b_pauses_seed$s" $PY scripts/adaptive_strong.py --seed $s --conditions canonical_events_pauses:50 canonical_events_pauses:inf --tag pauses; done
for s in 1 2 3 4 5; do run "c1_strong2_seed$s" $PY scripts/adaptive_strong.py --seed $s --conditions canonical_dst:2 downsample_low:2 --tag strong2; done
echo "$(date +%H:%M) review queue done" >> "$LOG/queue.txt"
touch "$LOG/QUEUE1_DONE"
rm -f "$LOG/RUNNING"
