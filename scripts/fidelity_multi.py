"""Preservation of the scorecard defenses on the free-use and long-term datasets (framework: PHASE8_REPORT.md).

Level 1 (trajectory fidelity) and the part of level 2 that needs no task geometry, on SapiMouse, DFL, Bogazici and
Buffalo, with the measures of fidelity.py, so the results are comparable with Findlater. Differences:
  - free-use segments have no target, so the amplitude is the distance between a segment's first and last point;
  - the MacKenzie measures (task axis and target) and the study conclusions (participant attributes and a published
    analysis) cannot be computed on these datasets.
Per dataset and condition (random sample of up to SAMPLE segments):
  path_dev, shape_dev, speed_r, endpoint_px, mt_err_ms   medians, as in fidelity.py
  kin_rho   mean Spearman correlation of raw and released per-segment peak speed, submovements, maximum lateral
            deviation and path efficiency (each segment's own start and end as the axis, as in privacy_free.py)
Output: results/phase9/fidelity_multi.csv

Usage: uv run python -I scripts/fidelity_multi.py [--datasets ...] [--sample N]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import bogazici  # noqa: E402
import buffalo  # noqa: E402
from anonymize import apply  # noqa: E402
from fidelity import CONDITIONS, SAMPLE, SEED, measures  # noqa: E402
from prior_attackers import free_raw  # noqa: E402
from privacy_free import KIN, kinematics  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase9"
SCORED = ["raw", "gauss16", "jitter40", "smooth400", "uniform_clock", "blend075", "events_kept", "down8", "down4",
          "down2", "down1", "k4", "k2", "k1", "k0"]  # the conditions of the Findlater scorecard
LOADERS = {
    "sapimouse": lambda: free_raw("sapimouse"),
    "dfl": lambda: free_raw("dfl"),
    "bogazici": bogazici.raw_segments,
    "buffalo": buffalo.raw_segments,
}


def clean(move: tuple) -> tuple:
    t, x, y = (np.asarray(v, dtype=float) for v in move)
    t, first = np.unique(t, return_index=True)  # drop duplicate timestamps
    return t, x[first], y[first]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(LOADERS))
    parser.add_argument("--sample", type=int, default=SAMPLE)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in args.datasets:
        moves, _meta = LOADERS[dataset]()
        moves = [clean(m) for m in moves]
        amplitude = np.array([np.hypot(x[-1] - x[0], y[-1] - y[0]) if len(t) >= 5 else 0.0 for t, x, y in moves])
        valid = np.flatnonzero(amplitude > 0)
        rng = np.random.default_rng(SEED)
        sample = np.sort(rng.choice(valid, min(args.sample, len(valid)), replace=False))
        raw = [moves[i] for i in sample]
        raw_kin = kinematics(raw)
        for name in SCORED:
            method, strength = CONDITIONS[name]
            r = np.random.default_rng(SEED)
            rel = raw if method == "none" else [apply(method, strength, *m, r) for m in raw]
            per = pd.DataFrame([measures(m0, m1, float(amplitude[i])) for i, m0, m1 in zip(sample, raw, rel, strict=True)])
            kin = raw_kin if method == "none" else kinematics(rel)
            rhos = []
            for column in KIN:
                pair = pd.concat([raw_kin.get(column), kin.get(column)], axis=1).dropna()
                varied = len(pair) > 2 and pair.iloc[:, 0].nunique() > 1 and pair.iloc[:, 1].nunique() > 1
                rhos.append(float(spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[0]) if varied else 0.0)
            rows.append({"dataset": dataset, "condition": name, "method": method, "strength": strength,
                         "segments": len(sample), **{f"{c}_median": float(per[c].median()) for c in per.columns},
                         "kin_rho": float(np.mean(rhos))})
            pd.DataFrame(rows).to_csv(OUT / "fidelity_multi.csv", index=False)
            row = rows[-1]
            print(f"  {dataset} {name}: path {row['path_dev_median']:.2f}%  shape {row['shape_dev_median']:.2f}%  "
                  f"speed r {row['speed_r_median']:.3f}  kin rho {row['kin_rho']:.2f}", flush=True)


if __name__ == "__main__":
    main()
