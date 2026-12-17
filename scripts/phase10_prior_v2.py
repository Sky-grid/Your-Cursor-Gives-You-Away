"""Findlater scorecard of the published baselines, rebuilt with the adaptive FCN (DESKTOP_TODO_1209 B1, 2026-12-09).

Why: prior_scorecard_findlater.csv was built before the FCN fill runs (fcnfill1/2, 2026-12-06). handoff_split_R_v2.csv
recomputed only the within R; the cross R and the lowest EER of the rows that gained the FCN stayed old.

Rule (unchanged; review_tables.build_card, approved D6):
  R_within / R_cross   the family with the highest mean over splits, strong set included. The strong-set candidate
                       is the all-probe-movement attacker (build_card: k = "all"); the FCN enters as fcn_all.
                       R_*_hw is the 95% t half-width of that family over the five splits.
  eer_within / eer_cross   the lowest k = 25 EER over every family run; the FCN enters at k = 25.
  MouseFaker keeps max(measured, raw R) for R (filtering attacker), as in phase10_prior_summary.py.
Base: results/phase10/prior_scorecard_findlater.csv. For every row the FCN (fcn_all for R, fcn k = 25 for EER) is
added as a candidate; a cell changes only if the FCN beats the current value. Per-split values come from
results/phase10/handoff_split_risk_v2.csv (splits 1-5; the three tolerance points 6-10). Check: the FCN means of the
fill runs are recomputed from results/phase2/adaptive_strong_fcnfill{1,2}_seed*.csv and must match.
dominated, target and dominated_by are recomputed on all rows exactly as in phase10_prior_summary.py; the targets table
is recomputed and compared with prior_targets_findlater.csv.
Outputs (refuse to overwrite), results/phase10/:
  prior_scorecard_findlater_v2.csv          same columns as prior_scorecard_findlater.csv
  prior_scorecard_findlater_v2_changes.csv  every changed cell: condition, column, old, new
  prior_targets_findlater_v2.csv            only if the targets table changed
Usage: uv run python -I -W ignore scripts/phase10_prior_v2.py
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase10_handoff import SIDE, TOL, hw, name_map  # noqa: E402
from scorecard import TARGETS, dominated, targets  # noqa: E402

P2, P10 = ROOT / "results" / "phase2", ROOT / "results" / "phase10"
BASE = P10 / "prior_scorecard_findlater.csv"
OUT = P10 / "prior_scorecard_findlater_v2.csv"
OUT_CH = P10 / "prior_scorecard_findlater_v2_changes.csv"
OUT_T = P10 / "prior_targets_findlater_v2.csv"
LABEL = "strong:fcn"  # build_card's label for the strong-set FCN (R: k = all; EER: k = 25)
EPS = 1e-9  # float noise: rows that already had the strong-set FCN reproduce it to ~1e-15


def check_fill(card: pd.DataFrame, long: pd.DataFrame) -> None:
    names = name_map(card)
    st = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(P2 / "adaptive_strong_fcnfill*_seed*.csv")))])
    st["condition"] = [names[(m, float(s))] for m, s in zip(st.method, st.strength, strict=True)]
    st["side"], st["k"] = st.protocol.map(SIDE), st.k.astype(str)
    g = st.groupby(["condition", "side", "k", "seed"])[["top1", "eer"]].mean().groupby(["condition", "side", "k"]).mean()
    worst = 0.0
    for (cond, side, k), r in g.iterrows():
        fam = "fcn" if k == "25" else "fcn_all"
        h = long[(long.condition == cond) & (long.side == side) & (long.family == fam)]
        worst = max(worst, abs(100 * r.top1 - h.top1.mean()), abs(100 * r.eer - h.eer.mean()))
    if worst > 1e-9:
        raise SystemExit(f"fcnfill files and handoff_split_risk_v2 disagree (max {worst}); stopping")
    print(f"check: {g.index.get_level_values(0).nunique()} fill conditions, FCN means equal the fill files "
          f"(max |diff| {worst:.1e})", flush=True)


def main() -> None:
    for p in (OUT, OUT_CH):
        if p.exists():
            raise SystemExit(f"{p.name} exists; not overwriting")
    card = pd.read_csv(BASE).set_index("condition")
    long = pd.read_csv(P10 / "handoff_split_risk_v2.csv")
    check_fill(card, long[long.splits == "1-5"])
    new = card.copy()
    changes = []

    def put(cond: str, col: str, val) -> None:
        old = new.at[cond, col]
        same = (pd.isna(old) and pd.isna(val)) or (not isinstance(val, str) and not isinstance(old, str)
                                                   and pd.notna(old) and pd.notna(val) and old == val) or old == val
        if not same:
            changes.append({"condition": cond, "column": col, "old": old, "new": val})
            new.at[cond, col] = val

    for cond in card.index:
        spl = "6-10" if cond in TOL else "1-5"
        g = long[(long.condition == cond) & (long.splits == spl)]
        for side in ("within", "cross"):
            fa = g[(g.family == "fcn_all") & (g.side == side)].sort_values("seed")
            f25 = g[(g.family == "fcn") & (g.side == side)].sort_values("seed")
            if len(fa) != 5 or len(f25) != 5:
                raise SystemExit(f"{cond} {side}: FCN on {len(fa)}/{len(f25)} splits; stopping")
            r = fa.top1.mean()
            if r > card.at[cond, f"R_{side}"] + EPS:
                put(cond, f"R_{side}", r)
                put(cond, f"R_{side}_hw", hw(fa.top1.to_numpy()))
                put(cond, f"argmax_{side}", LABEL)
            e = f25.eer.mean()
            if e < card.at[cond, f"eer_{side}"] - EPS:
                put(cond, f"eer_{side}", e)
                put(cond, f"argmin_eer_{side}", LABEL)

    new["dominated"] = dominated(new)
    raw = float(new.at["raw", "R_within"])
    tgt = pd.Series(0, index=new.index)
    for level, divisor in enumerate(TARGETS, start=1):
        tgt[new.R_within <= raw / divisor] = level
    pool = new.index[new.R_families == "max"]
    dom_by = pd.Series([" ".join(b for b in pool if b != a and new.at[b, "R_within"] < new.at[a, "R_within"]
                                 and new.at[b, "path_dev"] <= new.at[a, "path_dev"]
                                 and new.at[b, "shape_dev"] <= new.at[a, "shape_dev"]
                                 and new.at[b, "speed_r"] >= new.at[a, "speed_r"]) for a in new.index],
                       index=new.index)
    for cond in new.index:
        for col, val in (("target", int(tgt[cond])), ("dominated_by", dom_by[cond])):
            old = card.at[cond, col]
            if col == "dominated_by" and pd.isna(old):
                old = ""
            if str(old) != str(val):
                changes.append({"condition": cond, "column": col, "old": card.at[cond, col], "new": val})
            new.at[cond, col] = val
        if bool(new.at[cond, "dominated"]) != bool(card.at[cond, "dominated"]):
            changes.append({"condition": cond, "column": "dominated", "old": card.at[cond, "dominated"],
                            "new": new.at[cond, "dominated"]})
    new["dominated_by"] = new.dominated_by.replace("", np.nan)

    out = new.reset_index()[list(pd.read_csv(BASE, nrows=0).columns)]
    out.to_csv(OUT, index=False)
    ch = pd.DataFrame(changes, columns=["condition", "column", "old", "new"])
    ch.to_csv(OUT_CH, index=False)

    old_t = pd.read_csv(P10 / "prior_targets_findlater.csv")
    new_t = targets(new).reset_index(drop=True)
    same_t = (len(old_t) == len(new_t) and (old_t.condition == new_t.condition).all()
              and (old_t.best_measures.fillna("") == new_t.best_measures.fillna("")).all()
              and np.allclose(old_t.R_within, new_t.R_within))
    if not same_t:
        new_t.to_csv(OUT_T, index=False)
    print(ch.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    print(f"targets table {'unchanged' if same_t else 'CHANGED -> ' + OUT_T.name}", flush=True)
    print(f"-> {OUT.relative_to(ROOT)}, {OUT_CH.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
