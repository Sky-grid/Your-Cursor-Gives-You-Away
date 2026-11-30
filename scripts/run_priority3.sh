#!/usr/bin/env bash
# Priority 3: downsampling below 4 Hz, uniform-clock control, canonicalization + downsampling combos.
set -euo pipefail
cd "$(dirname "$0")/.."
for seed in 1 2 3 4 5; do
  uv run python -I -W ignore scripts/privacy_utility.py --seed $seed \
    --methods none downsample_low uniform_clock combo --tag _p3 \
    > results/phase2/logs/p3_seed$seed.txt 2>&1
  echo "seed $seed done"
done
