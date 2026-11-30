#!/usr/bin/env bash
# Overnight queue 2 (2026-10-13): starts when queue 1 (run_overnight.sh) has finished.
#   J4  Buffalo linkage vs gallery size and probe size
#   J5  attribute-inference defenses (duration blurring), alone and on top of downsampling to 4 Hz:
#       b) motor-impairment / age inference and study conclusions, a) adaptive neural re-identification
#       and utility, c) adaptive LDA and CCS re-identification
# No new job starts after DEADLINE (HHMM). Progress: results/phase7/logs/queue.txt
set -uo pipefail
cd "$(dirname "$0")/.."
export MOUSE_FULL_SPEED=1
LOG=results/phase7/logs
DEADLINE=${DEADLINE:-0815}
while [ -f "$LOG/RUNNING" ]; do sleep 30; done
touch "$LOG/RUNNING2"
uv run python -I -c "import ctypes, os, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
while os.path.exists(r'$LOG/RUNNING2'):
    time.sleep(60)" &

run() {  # run NAME CMD...
  local name=$1; shift
  if [ "$(date +%H%M)" -ge "$DEADLINE" ]; then
    echo "$(date +%H:%M) skip $name (deadline)" >> "$LOG/queue.txt"; return
  fi
  echo "$(date +%H:%M) start $name" >> "$LOG/queue.txt"
  "$@" > "$LOG/$name.txt" 2>&1
  echo "$(date +%H:%M) end $name exit=$?" >> "$LOG/queue.txt"
}

for s in 1 2 3 4 5; do run "j4_seed$s" uv run python -I -W ignore scripts/buffalo_scaling.py --seed $s; done
ATTR="time_warp:0.1 time_warp:0.2 time_warp:0.4 duration_quant:100 duration_quant:250 duration_quant:500 \
ds4_time_warp:0.1 ds4_time_warp:0.2 ds4_time_warp:0.4 ds4_duration_quant:100 ds4_duration_quant:250 \
ds4_duration_quant:500 downsample:4"
run "j5b_attr_utility" uv run python -I -W ignore scripts/accessibility_utility.py --tag _attr --conditions $ATTR
for s in 1 2 3 4 5; do
  run "j5a_seed$s" uv run python -I -W ignore scripts/privacy_utility.py --seed $s --tag _attr \
    --methods none time_warp duration_quant ds4_time_warp ds4_duration_quant
done
run "j5c_lda" uv run python -I -W ignore scripts/adaptive_lda_ccs.py --attackers lda --out adaptive_lda_ccs_attr.csv \
  --conditions raw down4 warp02 warp04 quant250 quant500 ds4_warp02 ds4_warp04 ds4_quant250 ds4_quant500
run "j5c_ccs" uv run python -I -W ignore scripts/adaptive_lda_ccs.py --attackers ccs2011_mcsvm --out adaptive_lda_ccs_attr.csv \
  --conditions raw down4 warp04 quant500 ds4_warp04 ds4_quant500
echo "$(date +%H:%M) queue 2 done" >> "$LOG/queue.txt"
rm -f "$LOG/RUNNING2"
