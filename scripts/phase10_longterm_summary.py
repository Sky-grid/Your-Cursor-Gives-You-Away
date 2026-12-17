"""Phase 10 stage 2: the tolerance-canonicalization points in the long-term scorecards (Bogazici, Buffalo; 2026-12-05).

The scorecards are built exactly as scorecard_longterm.py (approved framework, PHASE8_REPORT.md), with the three points
added as rows:
  R      maximum over the neural, FCN and LDA attackers (all re-fitted on released data) per split, mean over splits 1-5
  EER    lowest attacker-mean EER
  L1, kin_rho  fidelity_multi.py measures; for the points the mean over the five split releases
               (results/phase10/tol_fidelity_multi.csv)
  dominance and risk targets (1/2, 1/4, 1/8 of raw main R) as scorecard_longterm.dominated / targets
Inputs (read only): the files of scorecard_longterm.SETUP, results/phase7/{bogazici,buffalo}_tol_seed{1..5}.csv,
  results/phase9/fidelity_multi.csv, results/phase10/tol_fidelity_multi.csv.
Check (stops if it fails): without the points, R and EER reproduce results/phase9/scorecard_<dataset>.csv.
Outputs (refuse to overwrite): results/phase10/tol_longterm_scorecard_<dataset>.csv,
  results/phase10/tol_longterm_targets_<dataset>.csv, results/phase10/tol_longterm_splits.csv (R per split and family).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from scorecard_longterm import NAMES, SETUP, dominated, load, protection, targets  # noqa: E402

P7, P9, P10 = ROOT / "results" / "phase7", ROOT / "results" / "phase9", ROOT / "results" / "phase10"
POINTS = ["tol_e0_d0.2_s0.075", "tol_e0_d0_s0.075", "tol_e0_d0.3_s0"]
SEEDS = [1, 2, 3, 4, 5]
L1 = ["path_dev", "shape_dev", "speed_r", "kin_rho"]


def main() -> None:
    outs = [P10 / f"tol_longterm_{k}_{d}.csv" for d in SETUP for k in ("scorecard", "targets")]
    outs.append(P10 / "tol_longterm_splits.csv")
    for path in outs:
        if path.exists():
            raise SystemExit(f"{path.name} exists; not overwriting")
    fid = pd.read_csv(P9 / "fidelity_multi.csv")
    tfid = pd.read_csv(P10 / "tol_fidelity_multi.csv")
    split_rows = []
    for dataset, (patterns, columns, main_col) in SETUP.items():
        old = load(patterns)
        new = pd.concat([pd.read_csv(P7 / f"{dataset}_tol_seed{s}.csv") for s in SEEDS], ignore_index=True)
        new["condition"] = new.method
        if set(new.condition) != set(POINTS) or sorted(new.seed.unique()) != SEEDS:
            raise SystemExit(f"{dataset}: unexpected tol runs {sorted(set(new.condition))} {sorted(new.seed.unique())}")

        # Check: the existing conditions reproduce scorecard_<dataset>.csv.
        ref = pd.read_csv(P9 / f"scorecard_{dataset}.csv", index_col=0)
        mine = protection(old, columns)
        cols = [c for c in mine.columns if not c.startswith("seeds_")]
        gap = (mine.loc[ref.index, cols] - ref[cols]).abs().max().max()
        print(f"check {dataset} scorecard R/EER: max |diff| {gap:.2e}", flush=True)
        if not gap < 1e-9:
            raise SystemExit(f"{dataset}: existing conditions do not reproduce scorecard_{dataset}.csv; stopping")

        both = pd.concat([old, new], ignore_index=True)
        card = protection(both, columns)
        part = fid[fid.dataset == dataset].set_index("condition")
        pres = part[["path_dev_median", "shape_dev_median", "speed_r_median", "kin_rho"]]
        tpart = tfid[(tfid.dataset == dataset) & tfid.condition.isin(POINTS)]
        tpres = tpart.groupby("condition")[["path_dev_median", "shape_dev_median", "speed_r_median", "kin_rho"]].mean()
        card = card.join(pd.concat([pres, tpres]).rename(columns=lambda c: c.replace("_median", "")))
        for c in ("path_dev", "speed_r", "kin_rho"):
            card[f"{c}_min"] = card.index.map(tpart.groupby("condition")[f"{c}_median" if c != "kin_rho" else c].min())
            card[f"{c}_max"] = card.index.map(tpart.groupby("condition")[f"{c}_median" if c != "kin_rho" else c].max())

        # R per split and the family that sets it, for every condition of the card.
        for col, (protocol, group) in columns.items():
            sub = both[(both.protocol == protocol) & (both.group == group)]
            per = sub.groupby(["condition", "attacker", "seed"]).top1.mean().mul(100).reset_index()
            for (cond, seed), g in per.groupby(["condition", "seed"]):
                best = g.loc[g.top1.idxmax()]
                split_rows.append({"dataset": dataset, "risk": col, "condition": cond, "seed": seed,
                                   "R": best.top1, "family": best.attacker,
                                   **{f"top1_{a}": v for a, v in zip(g.attacker, g.top1, strict=True)}})
            fam = per.groupby(["condition", "attacker"]).top1.mean().unstack("attacker")
            card[f"{col}_family"] = fam.idxmax(axis=1)
            for a in fam.columns:
                card[f"{col}_{a}"] = fam[a]
        splits = pd.DataFrame([r for r in split_rows if r["dataset"] == dataset and r["risk"] == main_col])
        r_split = splits.pivot(index="condition", columns="seed", values="R")
        card["main_splits_below_k0"] = r_split.lt(r_split.loc["k0"], axis=1).sum(axis=1)

        scored = card.dropna(subset=[main_col, "path_dev"])
        card["dominated"] = dominated(scored, main_col).reindex(card.index, fill_value=False)
        k0 = card.loc["k0"]
        card["dominates_k0"] = [c != "k0" and bool(card.at[c, main_col] < k0[main_col]
                                                   and card.at[c, "path_dev"] <= k0.path_dev
                                                   and card.at[c, "shape_dev"] <= k0.shape_dev
                                                   and card.at[c, "speed_r"] >= k0.speed_r) for c in card.index]
        card["dominated_by"] = [" ".join(b for b in scored.index if b != a and scored.at[b, main_col] < scored.at[a, main_col]
                                         and scored.at[b, "path_dev"] <= scored.at[a, "path_dev"]
                                         and scored.at[b, "shape_dev"] <= scored.at[a, "shape_dev"]
                                         and scored.at[b, "speed_r"] >= scored.at[a, "speed_r"])
                                if a in scored.index else "" for a in card.index]
        tiers = targets(scored, main_col)
        order = [n for n in NAMES.values() if n in card.index] + POINTS
        card = card.loc[order]
        card.to_csv(P10 / f"tol_longterm_scorecard_{dataset}.csv")
        tiers.to_csv(P10 / f"tol_longterm_targets_{dataset}.csv", index=False)
        show = [*columns, *(c.replace("R_", "eer_") for c in columns), f"{main_col}_family", "main_splits_below_k0",
                "path_dev", "shape_dev", "speed_r", "kin_rho", "dominated", "dominates_k0"]
        print(f"== {dataset} (main risk: {main_col})\n{card[show].round(4).to_string()}", flush=True)
        print(tiers.round(2).to_string(index=False), flush=True)
    pd.DataFrame(split_rows).to_csv(P10 / "tol_longterm_splits.csv", index=False)
    print("-> results/phase10/tol_longterm_*.csv", flush=True)


if __name__ == "__main__":
    main()
