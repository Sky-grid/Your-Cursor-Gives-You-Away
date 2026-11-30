#!/usr/bin/env bash
# Priority 2 over five splits, one job at a time (low priority via lowpriority.py).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/phase2/logs
for seed in 1 2 3 4 5; do
  uv run python -I -W ignore scripts/adaptive_strong.py --seed $seed > results/phase2/logs/adaptive_strong_seed$seed.txt 2>&1
  echo "seed $seed done"
done
