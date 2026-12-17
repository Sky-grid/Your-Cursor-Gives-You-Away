"""Phase 10 stage 2: preservation of the tolerance-canonicalization points on Bogazici and Buffalo (2026-12-05).

User request 2026-12-05 ("Buffalo랑 Bogazici도 돌려줘"). The long-term scorecard (scorecard_longterm.py) uses L1 and
kin_rho from fidelity_multi.py; nothing new is defined here. Same SEED and SAMPLE segments as
results/phase9/fidelity_multi.csv, same measures (fidelity.measures; kin_rho = mean Spearman correlation of the four
privacy_free kinematic measures, a constant measure counted as 0).
Releases: tol_canon.tol_release on the whole dataset with seed = split s (1..5), the release the risk runs use
(bogazici_defenses.py / buffalo.py --tag tol); a session is meta.session (Bogazici: one recording day; Buffalo: one of
the three sessions). The sample is taken from that release. Only meta.session is read from the segment tables.
Check (stops if it fails): raw and k0 reproduce their rows of results/phase9/fidelity_multi.csv.
Output: results/phase10/tol_fidelity_multi.csv (dataset x condition x split; refuses to overwrite).
Usage: uv run python -I -W ignore scripts/tol_fidelity_multi.py
2026-12-05 (Phase 10 gaps): --datasets (any of fidelity_multi.LOADERS: sapimouse, dfl, bogazici, buffalo), --conditions
(tol_... names, released per seed as above; or scorecard names of fidelity.CONDITIONS / EXTRA such as k4_down8, released
as in fidelity_multi.py, split = 0), --seeds and --out. A SapiMouse or DFL session is one recording file. Without the
new options the run is as before.
       uv run python -I -W ignore scripts/tol_fidelity_multi.py --datasets sapimouse dfl bogazici buffalo \
           --conditions k4_down8 tol_e0_d0_s0.075 --out gap_fidelity_multi.csv
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from anonymize import apply  # noqa: E402
from fidelity import CONDITIONS, EXTRA, SAMPLE, SEED, measures  # noqa: E402
from fidelity_multi import LOADERS, clean  # noqa: E402
from privacy_free import KIN, kinematics  # noqa: E402
from tol_canon import tol_release  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase10" / "tol_fidelity_multi.csv"
DATASETS = ["bogazici", "buffalo"]
POINTS = ["tol_e0_d0.2_s0.075", "tol_e0_d0_s0.075", "tol_e0_d0.3_s0"]
SEEDS = [1, 2, 3, 4, 5]
TOL = re.compile("tol_e([0-9.]+)_d([0-9.]+)_s([0-9.]+)$")


def row_of(raw: list, raw_kin: pd.DataFrame, rel: list, amplitude: np.ndarray, sample: np.ndarray) -> dict:
    """fidelity_multi.main's measures for one release of the sample."""
    per = pd.DataFrame([measures(m0, m1, float(amplitude[i])) for i, m0, m1 in zip(sample, raw, rel, strict=True)])
    kin = kinematics(rel)
    rhos = []
    for column in KIN:
        pair = pd.concat([raw_kin.get(column), kin.get(column)], axis=1).dropna()
        varied = len(pair) > 2 and pair.iloc[:, 0].nunique() > 1 and pair.iloc[:, 1].nunique() > 1
        rhos.append(float(spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[0]) if varied else 0.0)
    return {"segments": len(sample), **{f"{c}_median": float(per[c].median()) for c in per.columns},
            "kin_rho": float(np.mean(rhos))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=list(LOADERS), default=DATASETS)
    parser.add_argument("--conditions", nargs="+", default=POINTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--out", default=OUT.name, help="file name in results/phase10/")
    args = parser.parse_args()
    out = OUT.with_name(args.out)
    bad = [c for c in args.conditions if not TOL.match(c) and c not in CONDITIONS | EXTRA]
    if bad:
        parser.error(f"unknown conditions {bad}")
    if out.exists():
        raise SystemExit(f"{out.name} exists; not overwriting")
    ref = pd.read_csv(ROOT / "results" / "phase9" / "fidelity_multi.csv")
    rows = []
    for dataset in args.datasets:
        moves, meta = LOADERS[dataset]()
        sessions = meta["session"].to_numpy()
        del meta  # nothing else from the segment table is used
        moves = [clean(m) for m in moves]
        amplitude = np.array([np.hypot(x[-1] - x[0], y[-1] - y[0]) if len(t) >= 5 else 0.0 for t, x, y in moves])
        valid = np.flatnonzero(amplitude > 0)
        rng = np.random.default_rng(SEED)
        sample = np.sort(rng.choice(valid, min(SAMPLE, len(valid)), replace=False))
        raw = [moves[i] for i in sample]
        raw_kin = kinematics(raw)

        # Check: raw and k0 as in fidelity_multi.py.
        r = np.random.default_rng(SEED)
        k0 = [apply("canonical", 1.0, *m, r) for m in raw]
        for name, rel in (("raw", raw), ("k0", k0)):
            mine = row_of(raw, raw_kin, rel, amplitude, sample)
            theirs = ref[(ref.dataset == dataset) & (ref.condition == name)].iloc[0]
            gap = max(abs(mine[c] - theirs[c]) for c in mine if c in theirs.index and c != "segments")
            print(f"  check {dataset} {name} vs fidelity_multi.csv: max |diff| {gap:.2e}", flush=True)
            if not gap < 1e-9 or mine["segments"] != theirs.segments:
                raise SystemExit(f"{dataset} {name} does not reproduce fidelity_multi.csv; stopping")
            rows.append({"dataset": dataset, "condition": name, "split": 0} | mine)

        for name in args.conditions:
            if not TOL.match(name):  # a scorecard condition, released as in fidelity_multi.py
                method, strength = (CONDITIONS | EXTRA)[name]
                r = np.random.default_rng(SEED)
                rel = [apply(method, strength, *m, r) for m in raw]
                rows.append({"dataset": dataset, "condition": name, "split": 0}
                            | row_of(raw, raw_kin, rel, amplitude, sample))
                row = rows[-1]
                print(f"  {dataset} {name}: path {row['path_dev_median']:.3f}%  shape {row['shape_dev_median']:.3f}%  "
                      f"speed r {row['speed_r_median']:.4f}  kin rho {row['kin_rho']:.3f}", flush=True)
                continue
            params = [float(v) for v in TOL.match(name).groups()]
            for seed in args.seeds:
                started = time.time()
                full = tol_release(moves, sessions, *params, seed=seed)
                rel = [full[i] for i in sample]
                rows.append({"dataset": dataset, "condition": name, "split": seed}
                            | row_of(raw, raw_kin, rel, amplitude, sample))
                row = rows[-1]
                print(f"  {dataset} {name} split {seed}: path {row['path_dev_median']:.3f}%  "
                      f"shape {row['shape_dev_median']:.3f}%  speed r {row['speed_r_median']:.4f}  "
                      f"kin rho {row['kin_rho']:.3f}  ({time.time() - started:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {out.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
