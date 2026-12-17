"""Paired comparison at matched risk on the Findlater scorecard (approved 2026-12-06).

Rule (results/phase10/PAIRED_COMPARISON_PROPOSAL_1206.md):
  sets       ours = canonicalization K = 4/2/1/0, the four combinations and the three Phase 10 tolerance points;
             existing = every other row with R_families == "max" except raw (published baselines included)
  pairing    both directions; a defense is paired with the closest point of the other set whose R_within is equal
             or lower (the side being challenged never carries more risk)
  judged     only pairs with R gap <= 2 points (Pantomime's +-2% protection-target tolerance); others are listed
  measures   the seven scorecard preservation measures, compared one by one at 3 decimals; no composite score
Counts are always from the viewpoint of ours (ours_better / ours_worse / tie).
Usage: uv run python -I -W ignore scripts/phase10_paired.py [--card results/phase10/prior_scorecard_findlater.csv]
       [--out results/phase10/paired_findlater.csv]   (refuses to overwrite)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from scorecard import PRESERVATION  # noqa: E402

OURS = ["k4", "k2", "k1", "k0", "k4_down8", "k2_down8", "k4_down4", "k2_down4",
        "tol_e0_d0.2_s0.075", "tol_e0_d0_s0.075", "tol_e0_d0.3_s0"]
GAP = 2.0


def compare(card: pd.DataFrame, ours: str, other: str) -> dict:
    better, worse, tie = [], [], []
    for m, higher in PRESERVATION.items():
        vo, vx = round(float(card.at[ours, m]), 3), round(float(card.at[other, m]), 3)
        if vo == vx:
            tie.append(m)
        elif (vo > vx) == higher:
            better.append(m)
        else:
            worse.append(m)
    return {"ours_better": len(better), "ours_worse": len(worse), "tie": len(tie),
            "measures_ours_better": " ".join(better), "measures_ours_worse": " ".join(worse)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default="results/phase10/prior_scorecard_findlater.csv")
    ap.add_argument("--out", default="results/phase10/paired_findlater.csv")
    a = ap.parse_args()
    out = ROOT / a.out
    if out.exists():
        raise SystemExit(f"{out.name} exists; not overwriting")
    card = pd.read_csv(ROOT / a.card).set_index("condition")
    card = card[card.R_families == "max"]
    missing = [c for c in OURS if c not in card.index]
    if missing:
        raise SystemExit(f"ours missing from the card: {missing}")
    existing = [c for c in card.index if c not in OURS and c != "raw"]
    rows = []
    for direction, side, pool in (("existing->ours", existing, OURS), ("ours->existing", OURS, existing)):
        for d in side:
            r = card.at[d, "R_within"]
            cand = card.loc[pool][card.loc[pool, "R_within"] <= r]
            row = {"direction": direction, "defense": d, "R": r, "R_hw": card.at[d, "R_within_hw"]}
            if cand.empty:
                rows.append(row | {"partner": "", "matched": False, "note": "no partner at or below this risk"})
                continue
            p = cand.R_within.idxmax()
            gap = r - card.at[p, "R_within"]
            ours, other = (p, d) if direction == "existing->ours" else (d, p)
            rows.append(row | {"partner": p, "partner_R": card.at[p, "R_within"],
                               "partner_R_hw": card.at[p, "R_within_hw"], "gap": gap, "matched": gap <= GAP,
                               **compare(card, ours, other)})
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)
    show = ["direction", "defense", "R", "partner", "partner_R", "gap", "matched", "ours_better", "ours_worse", "tie",
            "measures_ours_better"]
    print(res[[c for c in show if c in res.columns]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
