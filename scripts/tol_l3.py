"""Phase 10 stage 2: preservation level 3 (study conclusions) of the tolerance-canonicalization points per split.

User request 2026-12-05 ("분할별 L3 돌려줘"). The sweep computed L3 on the split 1 release only (tol_canon.py step 2,
seed = 1); this script computes it on the release of every confirmation split s = 6..10 (tol_canon.tol_release(seed = s),
the releases whose 5% tolerance was checked and whose risk, L1 and L2 were measured). L3 uses all 414 users; the split
only sets the noise draw. Nothing new is defined: the measures and their formulas are those of conclusion_fidelity.py
(scorecard L3, approved 2026-10-16): ci_overlap_all / _sig (Snoke et al. 2018, eq. 7), std_diff_all / _sig,
disjoint_sig, preserved / lost / reversed / preserved_large of the 43 raw-significant effects. tol_canon.py's
preserved / reversed / preserved_large are the same quantities (same study_effects and features).
Checks (the run stops if one fails):
  raw and k0 (conclusion_fidelity.condition_features, cached) reproduce the raw and k0 rows of results/phase8/conclusions.csv;
  the three points on split 1 reproduce preserved / reversed / preserved_large of results/phase10/tol_canon_summary_sweep.csv.
Outputs (refuse to overwrite): results/phase10/tol_l3_effects.csv (every coefficient, condition x split),
  results/phase10/tol_l3.csv (summary, condition x split; raw and k0 once, split = 0, as they draw no noise).
Usage: uv run python -I -W ignore scripts/tol_l3.py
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

from accessibility_utility import FEATS, condition_features, participants, study_effects  # noqa: E402
from conclusion_fidelity import KEY, interval  # noqa: E402
from privacy_utility import kinematics, throughput, windows  # noqa: E402
from tol_canon import tol_release  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
P10 = ROOT / "results" / "phase10"
OUT_EFFECTS, OUT_SUMMARY = P10 / "tol_l3_effects.csv", P10 / "tol_l3.csv"
POINTS = ["tol_e0_d0.2_s0.075", "tol_e0_d0_s0.075", "tol_e0_d0.3_s0"]
SEEDS = [6, 7, 8, 9, 10]
CHECK_SEED = 1
TOL_NAME = re.compile("tol_e([0-9.]+)_d([0-9.]+)_s([0-9.]+)$")


def summarize(effects: pd.DataFrame) -> pd.DataFrame:
    """conclusion_fidelity.main's summary, per (condition, split), against the raw coefficients."""
    base = effects[effects.condition == "raw"].set_index(KEY)
    lo_o, hi_o = interval(base)
    sig = base.p < 0.05
    large = sig & (base.beta.abs() >= 0.3)
    rows = []
    for (name, split), part in effects.groupby(["condition", "split"], sort=False):
        part = part.set_index(KEY).loc[base.index]
        lo_s, hi_s = interval(part)
        inter = np.minimum(hi_o, hi_s) - np.maximum(lo_o, lo_s)
        io = 0.5 * (inter / (hi_o - lo_o) + inter / (hi_s - lo_s))
        diff = (part.beta - base.beta).abs() / base.se
        p = part.p.fillna(1.0)
        same = np.sign(part.beta) == np.sign(base.beta)
        kept = (p < 0.05) & same
        rows.append({"condition": name, "split": split, "ci_overlap_all": float(io.median()),
                     "ci_overlap_sig": float(io[sig].median()), "std_diff_all": float(diff.median()),
                     "std_diff_sig": float(diff[sig].median()), "disjoint_sig": float((inter[sig] < 0).mean()),
                     "raw_sig": int(sig.sum()), "preserved": float(kept[sig].mean()),
                     "lost": float((p[sig] >= 0.05).mean()), "reversed": float(((p < 0.05) & ~same)[sig].mean()),
                     "preserved_large": float(kept[large].mean()), "n_large": int(large.sum())})
    return pd.DataFrame(rows)


def main() -> None:
    for path in (OUT_EFFECTS, OUT_SUMMARY):
        if path.exists():
            raise SystemExit(f"{path.name} exists; not overwriting")
    raw, meta = windows()
    meta = meta.reset_index(drop=True)
    meta["user"] = meta["user"].astype(str)
    sessions = meta.session.to_numpy()
    people = participants()

    effects = []
    for name, method in (("raw", "none"), ("k0", "canonical")):
        kin = condition_features(raw, meta, method, 0.0 if method == "none" else 1.0).dropna(subset=FEATS)
        effects += [r | {"condition": name, "split": 0} for r in study_effects(kin, people)]
    for name in POINTS:
        spec = tuple(float(v) for v in TOL_NAME.match(name).groups())
        for seed in [CHECK_SEED, *SEEDS]:
            started = time.time()
            moves = tol_release(raw, sessions, *spec, seed=seed)
            kin = kinematics(moves, meta)[FEATS].assign(user=meta.user.to_numpy(), task=meta.task.to_numpy())
            kin = kin.merge(throughput(moves, meta).rename("tp").reset_index(), on="user", how="left")
            kin = kin.dropna(subset=FEATS)
            effects += [r | {"condition": name, "split": seed} for r in study_effects(kin, people)]
            print(f"  {name} split {seed}: L3 ({time.time() - started:.0f} s)", flush=True)
    effects = pd.DataFrame(effects)
    summary = summarize(effects)

    # Check 1: raw and k0 reproduce results/phase8/conclusions.csv.
    ref = pd.read_csv(ROOT / "results" / "phase8" / "conclusions.csv").set_index("condition")
    cols = [c for c in ref.columns if c in summary.columns]
    mine = summary[summary.split == 0].set_index("condition")[cols]
    gap = (mine - ref.loc[mine.index, cols]).abs().max().max()
    print(f"check raw/k0 vs conclusions.csv: max |diff| {gap:.2e}", flush=True)
    if not gap < 1e-9:
        raise SystemExit("raw/k0 do not reproduce conclusions.csv; stopping")
    # Check 2: split 1 reproduces the sweep's L3 (tol_canon.py step 2).
    sweep = pd.read_csv(P10 / "tol_canon_summary_sweep.csv").set_index("condition")
    l3 = ["preserved", "reversed", "preserved_large"]
    s1 = summary[summary.split == CHECK_SEED].set_index("condition")[l3]
    gap = (s1 - sweep.loc[s1.index, l3]).abs().max().max()
    print(f"check split {CHECK_SEED} vs tol_canon_summary_sweep.csv: max |diff| {gap:.2e}", flush=True)
    if not gap < 1e-9:
        raise SystemExit("split 1 does not reproduce the sweep's L3; stopping")

    keep = summary.split.isin([0, *SEEDS])  # split 1 was only the check
    effects[effects.split.isin([0, *SEEDS])].to_csv(OUT_EFFECTS, index=False)
    summary[keep].to_csv(OUT_SUMMARY, index=False)
    show = ["ci_overlap_all", "ci_overlap_sig", "preserved", "lost", "reversed", "preserved_large"]
    print(summary[keep].groupby("condition", sort=False)[show].agg(["mean", "min", "max"]).round(3).T.to_string(),
          flush=True)
    print(f"-> {OUT_EFFECTS.relative_to(ROOT)}, {OUT_SUMMARY.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
