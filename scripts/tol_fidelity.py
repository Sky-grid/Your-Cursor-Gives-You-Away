"""Phase 10 stage 2: preservation levels 1 and 2 of the tolerance-canonicalization points (2026-12-05).

User request 2026-12-05 ("CCS·FCN이랑 L1·L2부터 돌려줘"). The points are the three kept by the approved
selection rule and the replacement round (results/phase10/PHASE10_REPLACE_SUMMARY.md). The measures and their
code are the approved ones (scorecard.py, defense evaluation of 2026-10-16); nothing new is defined here.

  L1 and the MacKenzie part of L2: fidelity.measures / fidelity.mackenzie on the same SAMPLE movements (fidelity.SEED)
     as results/phase8/fidelity.csv; columns named as there.
  L2 from privacy_utility.py: endpoint_px, mt_err_ms, tp_rel_err (held-out users of the split), kin_rho_* (Spearman,
     held-out users) and task_acc (shrinkage LDA on the kinematic features, trained on the split's training users).
     kin_rho = mean of the four kin_rho_*, a constant measure counted as 0 (decision D1, 2026-12-01);
     mk_rho = mean of the seven mk_rho_*, NaN counted as 0 (scorecard.py).
Releases: tol_canon.tol_release(seed = s) for the confirmation splits s = 6..10, the releases whose 5% tolerance was
checked (tol_canon_tpcheck_confirm*.csv); the train/held-out users are those of split s. k0 draws no noise: one release,
L2 per split. Checks (the run stops if one fails): k0's L1/MacKenzie columns equal the k0 row of fidelity.csv, and k0's
L2 for split 1 equals results/phase2/privacy_utility_seed1_full.csv.

Output: results/phase10/tol_fidelity.csv (one row per condition x split; refuses to overwrite).
Usage: uv run python -I -W ignore scripts/tol_fidelity.py
"""
from __future__ import annotations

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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402

import fidelity  # noqa: E402
from anonymize import apply  # noqa: E402
from metric_attack import TRAIN_FRACTION, split_users  # noqa: E402
from privacy_utility import KIN, kinematics, throughput, windows  # noqa: E402
from tol_canon import tol_release  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase10" / "tol_fidelity.csv"
POINTS = ["tol_e0_d0.2_s0.075", "tol_e0_d0_s0.075", "tol_e0_d0.3_s0"]
SEEDS = [6, 7, 8, 9, 10]
NAME = re.compile(r"tol_e([\d.]+)_d([\d.]+)_s([\d.]+)$")


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists; not overwriting")
    raw, meta = windows()
    meta = meta.reset_index(drop=True)
    meta["user"] = meta["user"].astype(str)
    sessions = meta.session.to_numpy()
    rng = np.random.default_rng(fidelity.SEED)
    valid = np.flatnonzero((meta.amplitude.fillna(0) > 0).to_numpy())
    sample = np.sort(rng.choice(valid, fidelity.SAMPLE, replace=False))
    start, goal = meta[["start_x", "start_y"]].to_numpy(float), meta[["target_x", "target_y"]].to_numpy(float)
    width = meta.width.to_numpy(float)
    pointing = [k for k, i in enumerate(sample) if meta.task[i] == "Pointing"]

    def mk_frame(moves: list) -> pd.DataFrame:
        return pd.DataFrame([fidelity.mackenzie(*moves[k], start[sample[k]], goal[sample[k]], width[sample[k]])
                             for k in pointing], columns=fidelity.MK)

    def level1(rel: list) -> dict:
        """fidelity.py main loop, unchanged, on the released sample movements."""
        per = pd.DataFrame([fidelity.measures(raw[i], m, float(meta.amplitude[i]))
                            for i, m in zip(sample, rel, strict=True)])
        row = {**{f"{c}_median": float(per[c].median()) for c in per.columns},
               **{f"{c}_mean": float(per[c].mean()) for c in per.columns}}
        mk = mk_frame(rel)
        for c in fidelity.MK:
            pair = pd.concat([raw_mk[c], mk[c]], axis=1).dropna()
            varied = pair.iloc[:, 0].nunique() > 1 and pair.iloc[:, 1].nunique() > 1
            row[f"mk_rho_{c}"] = float(spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[0]) if varied else np.nan
            row[f"mk_ratio_{c}"] = float(pair.iloc[:, 1].abs().mean() / pair.iloc[:, 0].abs().mean())
        row["mk_rho"] = float(np.mean([0.0 if np.isnan(row[f"mk_rho_{c}"]) else row[f"mk_rho_{c}"]
                                       for c in fidelity.MK]))
        row["n_pointing"] = len(pointing)
        return row

    def level2(moves: list, kin: pd.DataFrame, seed: int) -> dict:
        """privacy_utility.py utility block, unchanged, for the users of split `seed`."""
        train_users = split_users(meta.user.unique(), TRAIN_FRACTION, seed)
        is_train = meta.user.isin(train_users).to_numpy()
        eval_users = set(meta.user.unique()) - train_users
        held = ~is_train
        end = np.array([[px[-1], py[-1]] for _t, px, py in moves])
        mt = np.array([t[-1] - t[0] for t, _x, _y in moves])
        row = {"endpoint_px": float(np.linalg.norm(end - raw_end, axis=1)[held].mean()),
               "mt_err_ms": float(np.abs(mt - raw_mt)[held].mean())}
        tp = throughput(moves, meta)
        common = raw_tp.index.intersection(tp.index).intersection(pd.Index(sorted(eval_users)))
        row["tp_rel_err"] = float((np.abs(tp[common] - raw_tp[common]) / raw_tp[common]).median())
        for column in KIN:
            pair = pd.concat([raw_kin[column], kin[column]], axis=1).loc[held].dropna()
            row[f"kin_rho_{column}"] = float(spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[0])
        row["kin_rho"] = float(np.mean([0.0 if np.isnan(row[f"kin_rho_{c}"]) else row[f"kin_rho_{c}"] for c in KIN]))
        feats = kin.fillna(kin.median())
        columns = [c for c in feats.columns if feats[c].notna().all()]
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        lda.fit(feats.loc[is_train, columns].to_numpy(), meta.task[is_train])
        row["task_acc"] = float(lda.score(feats.loc[held, columns].to_numpy(), meta.task[held]))
        return row

    raw_mk = mk_frame([raw[i] for i in sample])
    raw_kin = kinematics(raw, meta)
    raw_tp = throughput(raw, meta)
    raw_end = np.array([[x[-1], y[-1]] for _t, x, y in raw])
    raw_mt = np.array([t[-1] - t[0] for t, _x, _y in raw])
    rows = []

    # k0: deterministic release; checks against the approved runs first.
    started = time.time()
    k0 = [apply("canonical", 1.0, t, x, y, np.random.default_rng(fidelity.SEED)) for t, x, y in raw]
    k0_l1 = level1([k0[i] for i in sample])
    old = pd.read_csv(ROOT / "results" / "phase8" / "fidelity.csv").set_index("condition").loc["k0"]
    diff = max(abs(k0_l1[c] - old[c]) for c in old.index if c in k0_l1 and pd.notna(old[c]))
    print(f"check k0 L1/MacKenzie against fidelity.csv: max |diff| {diff:.2e}", flush=True)
    if not diff < 1e-9:
        raise SystemExit("k0 L1 does not reproduce fidelity.csv; stopping")
    k0_kin = kinematics(k0, meta)
    seed1 = level2(k0, k0_kin, 1)
    pu = pd.read_csv(ROOT / "results" / "phase2" / "privacy_utility_seed1_full.csv")
    pu = pu[(pu.method == "canonical") & (pu.strength == 1.0)].iloc[0]
    cols = ["endpoint_px", "mt_err_ms", "tp_rel_err", *[f"kin_rho_{c}" for c in KIN], "task_acc"]
    diff = max(abs(seed1[c] - pu[c]) for c in cols if pd.notna(pu[c]))
    nan_match = all(np.isnan(seed1[c]) == pd.isna(pu[c]) for c in cols)
    print(f"check k0 L2 split 1 against privacy_utility_seed1_full.csv: max |diff| {diff:.2e}, NaN pattern "
          f"{'same' if nan_match else 'DIFFERENT'}", flush=True)
    if not (diff < 1e-9 and nan_match):
        raise SystemExit("k0 L2 does not reproduce privacy_utility; stopping")
    for seed in SEEDS:
        rows.append({"condition": "k0", "release_seed": np.nan, "split": seed, **k0_l1, **level2(k0, k0_kin, seed)})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"  k0 ({time.time() - started:.0f} s)", flush=True)

    for name in POINTS:
        spec = tuple(float(v) for v in NAME.match(name).groups())
        for seed in SEEDS:
            started = time.time()
            moves = tol_release(raw, sessions, *spec, seed=seed)
            row = {"condition": name, "release_seed": seed, "split": seed, **level1([moves[i] for i in sample]),
                   **level2(moves, kinematics(moves, meta), seed)}
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT, index=False)
            print(f"  {name} seed {seed}: path {row['path_dev_median']:.2f}%  shape {row['shape_dev_median']:.2f}%  "
                  f"speed r {row['speed_r_median']:.3f}  mk_rho {row['mk_rho']:.3f}  kin_rho {row['kin_rho']:.3f}  "
                  f"task_acc {row['task_acc']:.3f}  tp {row['tp_rel_err']:.4f} ({time.time() - started:.0f} s)",
                  flush=True)
    print(f"-> {OUT.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
