#!/usr/bin/env bash
# Repeat the neural linkage attack over five user splits (seed = split and training seed).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/phase1/logs
for seed in 1 2 3 4 5; do
  uv run python -I -W ignore scripts/metric_attack.py --train findlater --tag split$seed --seed $seed \
    > results/phase1/logs/split$seed.txt 2>&1
  echo "split $seed done"
done
