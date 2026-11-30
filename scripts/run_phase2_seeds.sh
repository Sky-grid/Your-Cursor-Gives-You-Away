#!/usr/bin/env bash
# Phase 2 over five user splits: all anonymizers, static and adaptive attackers.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/phase2/logs
for seed in 1 2 3 4 5; do
  uv run python -I -W ignore scripts/privacy_utility.py --seed $seed \
    --methods none gauss jitter downsample smooth canonical canonical_events --tag _full \
    > results/phase2/logs/full_seed$seed.txt 2>&1
  echo "seed $seed done"
done
