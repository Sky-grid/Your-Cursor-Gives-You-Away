"""Where do the wrong matches go? A check of the "minority-device" reading of the device table (review C6).

In the mixed gallery (all held-out Findlater users enrolled together) touchpad users are linked more often than
mouse users; the manuscript explains this by fewer enrolled users sharing their device. If the device shapes
the confusions, a wrong top-1 match goes to a user of the owner's own device more often than the share of such
users among the other enrolled users.

Inputs
  results/phase4/device_preds_{part}_seed{N}.csv   per-probe predictions (device_split.py --part {part} --save-preds)
  results/phase4/device_rerun_{part}_seed{N}.csv   summary of the same run: Top-1 recomputed from the per-probe
                                                   rows must equal it (consistency check, printed)
  results/phase4/device_{part}_seed{N}.csv         the earlier run used in the manuscript (Top-1 for comparison;
                                                   the attackers were re-trained, so small differences are expected)
Mixed view only (a homogeneous gallery holds one device, so every wrong match has the owner's device).

Per seed and cell (method, strength, attacker, protocol, owner device):
  top1            Top-1, mean over task x repeat cells (as in device_{part}_seed{N}.csv)
  wrong           wrong top-1 matches, tasks and repeats pooled
  same_share      share of the wrong matches whose predicted user has the owner's device
  expected_share  the share if a wrong match went to any other enrolled user with equal probability, i.e. the
                  device proportion among the other enrolled users, (enrolled_same_device - 1) / (enrolled - 1),
                  averaged over the same wrong probes
  excess          same_share - expected_share (percentage points)
"other" lumps trackball, joystick and other devices (3-7 evaluation users), so its "same device" is that group.

Output: results/phase4/device_errors.csv (part a1; device_errors_{part}.csv for a2): means over seeds with 95%
t half-widths (*_hw), Top-1 and shares in %, probes and wrong as means per seed.
--smoke reads smoke_device_preds_{part}_seed{N}.csv (and smoke_device_rerun_...) and writes
smoke_device_errors[_{part}].csv.

Usage: uv run python -I -W ignore scripts/device_errors.py [--part a1|a2] [--smoke]
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
P4 = ROOT / "results" / "phase4"
KEYS = ["method", "strength", "attacker", "protocol", "owner_device"]
MEASURES = ["top1", "top1_original", "same_share", "expected_share", "excess"]


def hw(values: pd.Series) -> float:
    values = values.dropna()
    if len(values) < 2:
        return np.nan
    return float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))


def seed_files(prefix: str, part: str) -> dict[int, Path]:
    pattern = re.compile(rf"^{prefix}device_preds_{part}_seed(\d+)\.csv$")
    found = {}
    for path in P4.iterdir():
        match = pattern.match(path.name)
        if match:
            found[int(match.group(1))] = path
    return dict(sorted(found.items()))


def summary_top1(path: Path) -> pd.Series | None:
    """Top-1 per cell of a device_split summary file (mixed view), mean over task x repeat rows."""
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    frame = frame[frame.view == "mixed"].rename(columns={"device": "owner_device"})
    return frame.groupby(KEYS).top1.mean()


def per_seed(preds: pd.DataFrame) -> pd.DataFrame:
    mixed = preds[preds.view == "mixed"]
    probes = mixed.groupby(KEYS).size().rename("probes")
    top1 = mixed.groupby([*KEYS, "group", "repeat"]).correct.mean().groupby(level=KEYS).mean().rename("top1")
    wrong = mixed[~mixed.correct].assign(
        same=lambda f: f.predicted_device == f.owner_device,
        expected=lambda f: (f.enrolled_same_device - 1) / (f.enrolled - 1))
    errors = wrong.groupby(KEYS).agg(wrong=("same", "size"), same_share=("same", "mean"),
                                     expected_share=("expected", "mean"))
    table = pd.concat([probes, top1, errors], axis=1)
    table["wrong"] = table["wrong"].fillna(0).astype(int)
    table["excess"] = table.same_share - table.expected_share
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["a1", "a2"], default="a1")
    parser.add_argument("--smoke", action="store_true", help="read the smoke_ outputs of device_split.py")
    args = parser.parse_args()
    prefix = "smoke_" if args.smoke else ""
    files = seed_files(prefix, args.part)
    if not files:
        sys.exit(f"no {prefix}device_preds_{args.part}_seed*.csv in {P4}; run device_split.py --save-preds first")
    tables = []
    for seed, path in files.items():
        preds = pd.read_csv(path)
        table = per_seed(preds)
        rerun = summary_top1(P4 / f"{prefix}device_rerun_{args.part}_seed{seed}.csv")
        if rerun is None:
            print(f"seed {seed}: no rerun summary, consistency check skipped")
        else:
            gap = (table.top1 - rerun.reindex(table.index)).abs().max()
            print(f"seed {seed}: Top-1 from per-probe rows vs rerun summary, max |difference| {gap:.2e}"
                  + ("" if gap < 1e-9 else "  MISMATCH"))
        original = None if args.smoke else summary_top1(P4 / f"device_{args.part}_seed{seed}.csv")
        table["top1_original"] = original.reindex(table.index) if original is not None else np.nan
        tables.append(table.reset_index().assign(seed=seed))
    frame = pd.concat(tables, ignore_index=True)

    rows = []
    for key, part in frame.groupby(KEYS):
        row = dict(zip(KEYS, key, strict=True)) | {"seeds": part.seed.nunique(), "probes": part.probes.mean(),
                                                    "wrong": part.wrong.mean()}
        for col in MEASURES:
            row[col] = 100 * part[col].mean()
            row[f"{col}_hw"] = 100 * hw(part[col])
        rows.append(row)
    result = pd.DataFrame(rows)
    out = P4 / f"{prefix}device_errors{'' if args.part == 'a1' else '_' + args.part}.csv"
    result.to_csv(out, index=False)
    show = result[[*KEYS, "seeds", "probes", "wrong", "top1", "top1_original", "same_share", "expected_share",
                   "excess", "excess_hw"]]
    print(show.round(1).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
