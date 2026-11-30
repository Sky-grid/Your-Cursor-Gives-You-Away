#!/usr/bin/env bash
# Priority 4 continuation (approved by the user to run all): wait for a1, then Bogazici, then a2.
set -euo pipefail
cd "$(dirname "$0")/.."
A1_DONE="$1"
until grep -q "a1 seed 5 done" "$A1_DONE" 2>/dev/null; do sleep 30; done
for seed in 1 2 3 4 5; do
  uv run python -I -W ignore scripts/bogazici.py --seed $seed > results/phase4/logs/bogazici_seed$seed.txt 2>&1
  echo "bogazici seed $seed done"
done
for seed in 1 2 3 4 5; do
  uv run python -I -W ignore scripts/device_split.py --part a2 --seed $seed > results/phase4/logs/a2_seed$seed.txt 2>&1
  echo "a2 seed $seed done"
done
