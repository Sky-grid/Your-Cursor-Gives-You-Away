#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/phase4/logs
for seed in 1 2 3 4 5; do
  uv run python -I -W ignore scripts/device_split.py --part a1 --seed $seed > results/phase4/logs/a1_seed$seed.txt 2>&1
  echo "a1 seed $seed done"
done
