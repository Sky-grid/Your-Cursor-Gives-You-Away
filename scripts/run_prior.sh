#!/usr/bin/env bash
# Prior-attacker reproduction over five splits (one job at a time, low priority via lowpriority.py).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -I -W ignore scripts/prior_attackers.py --seed 1 --attackers ccs2011_mcsvm --tag _mc \
  > results/phase1/logs/prior_split1_mc.txt 2>&1
echo "split 1 (multiclass) done"
for seed in 2 3 4 5; do
  uv run python -I -W ignore scripts/prior_attackers.py --seed $seed > results/phase1/logs/prior_split$seed.txt 2>&1
  echo "split $seed done"
done
