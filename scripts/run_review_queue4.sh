#!/usr/bin/env bash
# Review queue 4 (2026-12-01): downsampling between 8 and 4 Hz (7 Hz = down7, 6 Hz = down6), from
# paper/section8/run_guide_mid_rates_1201.md. Question: does downsampling alone reach the same preservation at the
# same risk as K = 4 + 8 Hz? Judged with the approved rules only (R = family maximum, dominance, risk targets).
# One job at a time at low priority (each script calls lowpriority.lower()); no MOUSE_FULL_SPEED.
# Checks done before this queue (results/review/logs/queue.txt, "mid-rate checks"): privacy_utility split 1 (kept as
# split 1 of this run), adaptive_strong --smoke, adaptive_lda_ccs --smoke, fidelity --smoke.
# The queue stops at the first failing job. All outputs use new names (_mid / mid / _v3); nothing is overwritten.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=results/review/logs
mkdir -p "$LOG"
touch "$LOG/RUNNING4"
uv run python -I -c "import ctypes, os, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
while os.path.exists(r'$LOG/RUNNING4'):
    time.sleep(60)" &

run() {  # run NAME CMD...; returns the job's exit code
  local name=$1; shift
  echo "$(date +%H:%M) start $name" >> "$LOG/queue.txt"
  "$@" > "$LOG/$name.txt" 2>&1
  local code=$?
  echo "$(date +%H:%M) end $name exit=$code" >> "$LOG/queue.txt"
  return $code
}
stop() { echo "$(date +%H:%M) review queue 4 stopped after a failure" >> "$LOG/queue.txt"; rm -f "$LOG/RUNNING4"; exit 1; }
PY="uv run python -I -W ignore"

echo "$(date +%H:%M) review queue 4 start (mid rates)" >> "$LOG/queue.txt"
# 1. neural adaptive attacker and L2 measures (GPU); split 1 ran as the check
for s in 2 3 4 5; do
  run "mid_pu_seed$s" $PY scripts/privacy_utility.py --seed $s --configs downsample:6 downsample:7 --tag _mid || stop
done
# 2. strong attack set (GPU)
for s in 1 2 3 4 5; do
  run "mid_strong_seed$s" $PY scripts/adaptive_strong.py --seed $s --conditions downsample:6 downsample:7 --tag mid || stop
done
# 3. adaptive LDA and CCS (CPU)
run mid_lda_ccs $PY scripts/adaptive_lda_ccs.py --conditions down6 down7 --out adaptive_lda_ccs_mid.csv || stop
# 4. L1 and MacKenzie (CPU)
run mid_fidelity $PY scripts/fidelity.py --conditions down6 down7 --out fidelity_mid.csv || stop
# 5. L3 study conclusions (CPU)
run mid_l3 $PY scripts/conclusion_fidelity.py --conditions down7 down6 --tag mid || stop
# 6. scorecard v3 (reads result files only)
run mid_final3 $PY scripts/review_tables.py final3 || stop
echo "$(date +%H:%M) review queue 4 done" >> "$LOG/queue.txt"
rm -f "$LOG/RUNNING4"
