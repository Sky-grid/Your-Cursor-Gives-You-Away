"""Defense scorecard: protection and preservation of every defense in one table (results/phase8/scorecard.csv).

Defense evaluation (approved 2026-10-16), kept separate from attacker evaluation (Top-1/Top-5/EER of each
attacker on raw data):

Protection
  R_within, R_cross   residual risk: Top-1 (%) of the strongest adaptive attacker, i.e. the maximum over the
                      attacker families retrained on released data (results/phase2/attacker_max.csv).
                      R_families = "max" for the 15 conditions run with every family; for the other
                      strengths only the neural attacker was run (R_families = "neural"), a lower bound.
  eer_within, eer_cross  lowest adaptive EER (%) over the families run (1:1 linkage; secondary)
Preservation
  L1 trajectory   path_dev, shape_dev (% of amplitude, medians), speed_r (median)        fidelity.py
  L2 measures     endpoint_px, mt_err_ms, tp_rel_err, task_acc, kin_rho (mean of the four per-trial
                  kinematic correlations; privacy_utility.py, 5 seeds), mk_rho (mean Spearman correlation
                  of the seven MacKenzie et al. (2001) path measures; fidelity.py). A measure that becomes
                  constant after the defense (e.g. no direction changes left after K = 0) keeps no per-trial
                  information and counts as 0; fidelity.py leaves its correlation undefined (NaN).
  L3 conclusions  ci_overlap_all / _sig (median interval overlap), preserved / lost / reversed
                                                                                          conclusion_fidelity.py
Decision rule: R-U map (risk against each preservation measure); a defense is dominated when another one
has a lower R_within and is at least as good on every L1 measure (see `dominated`). Defenses are then compared
at matched risk: three risk targets at 1/2, 1/4 and 1/8 of the raw-data R_within (approved 2026-10-18).
Only defenses run with every attacker family are assigned to a target. results/phase8/targets.csv lists, per
target, the qualifying defenses and on which of the seven PRESERVATION measures each one is best.

Usage: uv run python -I scripts/scorecard.py
"""

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PHASE2, OUT = ROOT / "results" / "phase2", ROOT / "results" / "phase8"
KIN = ["kin_rho_peak_speed", "kin_rho_n_submoves", "kin_rho_max_lateral", "kin_rho_path_eff"]
MK = ["tre", "tac", "mdc", "odc", "mv", "me", "mo"]
TARGETS = (2, 4, 8)  # risk targets: raw-data R_within divided by these
PRESERVATION = {"path_dev": False, "shape_dev": False, "speed_r": True, "mk_rho": True, "kin_rho": True,
                "ci_overlap_all": True, "preserved": True}  # measure -> higher is better


def neural() -> pd.DataFrame:
    files = [f for tag in ("full", "p3", "dst", "attr") for f in glob.glob(str(PHASE2 / f"privacy_utility_seed*_{tag}.csv"))]
    frame = pd.concat([pd.read_csv(f) for f in files])
    frame["kin_rho"] = frame[KIN].mean(axis=1)
    cols = ["adaptive_within_top1", "adaptive_cross_top1", "adaptive_within_eer", "adaptive_cross_eer",
            "endpoint_px", "mt_err_ms", "tp_rel_err", "task_acc", "kin_rho"]
    return frame.groupby(["method", "strength"])[cols].mean().reset_index()


def lda_ccs_eer() -> pd.DataFrame:
    frame = pd.read_csv(PHASE2 / "adaptive_lda_ccs.csv")
    frame["side"] = frame.protocol.str.replace("findlater-", "")
    eer = frame.groupby(["condition", "side", "attacker"]).eer.mean().groupby(["condition", "side"]).min()
    return eer.unstack("side").add_prefix("lda_ccs_eer_")


def dominated(card: pd.DataFrame) -> pd.Series:
    """A defense is dominated if a defense with confirmed residual risk (all families run) has a lower R_within and is
    at least as good on all three L1 measures; a neural-only R is a lower bound, so it can be dominated but not dominate."""
    out = pd.Series(False, index=card.index)
    for a in card.index:
        for b in card.index[card.R_families == "max"]:
            if b != a and (card.at[b, "R_within"] < card.at[a, "R_within"]
                           and card.at[b, "path_dev"] <= card.at[a, "path_dev"]
                           and card.at[b, "shape_dev"] <= card.at[a, "shape_dev"]
                           and card.at[b, "speed_r"] >= card.at[a, "speed_r"]):
                out[a] = True
                break
    return out


def targets(card: pd.DataFrame) -> pd.DataFrame:
    raw = float(card.at["raw", "R_within"])
    rows = []
    for level, divisor in enumerate(TARGETS, start=1):
        part = card[(card.R_families == "max") & (card.R_within <= raw / divisor)]
        best = {m: part[m].idxmax() if higher else part[m].idxmin() for m, higher in PRESERVATION.items()}
        for name in part.index:
            wins = [m for m in PRESERVATION if best[m] == name]
            rows.append({"target": level, "threshold": raw / divisor, "condition": name,
                         "R_within": part.at[name, "R_within"], "best_on": len(wins), "best_measures": " ".join(wins)})
    return pd.DataFrame(rows)


def main() -> None:
    fid = pd.read_csv(OUT / "fidelity.csv")
    card = fid[["condition", "method", "strength"]].copy()
    card["path_dev"], card["shape_dev"], card["speed_r"] = fid.path_dev_median, fid.shape_dev_median, fid.speed_r_median
    card["mk_rho"] = fid[[f"mk_rho_{c}" for c in MK]].fillna(0.0).mean(axis=1)
    card = card.merge(neural(), on=["method", "strength"], how="left")

    risk = pd.read_csv(PHASE2 / "attacker_max.csv").set_index("condition")
    card = card.set_index("condition").join(risk[["max_within", "max_cross"]]).join(lda_ccs_eer())
    has_max = card.max_within.notna()
    card["R_families"] = np.where(has_max, "max", np.where(card.adaptive_within_top1.notna(), "neural", ""))
    card["R_within"] = card.max_within.fillna(card.adaptive_within_top1 * 100)
    card["R_cross"] = card.max_cross.fillna(card.adaptive_cross_top1 * 100)
    for side in ("within", "cross"):
        card[f"eer_{side}"] = 100 * card[[f"adaptive_{side}_eer", f"lda_ccs_eer_{side}"]].min(axis=1)

    conclusions = OUT / "conclusions.csv"
    if conclusions.exists():
        card = card.join(pd.read_csv(conclusions).set_index("condition"))
    scored = card.R_within.notna()
    card["dominated"] = False
    card.loc[scored, "dominated"] = dominated(card[scored])
    raw = float(card.at["raw", "R_within"])
    card["target"] = 0
    for level, divisor in enumerate(TARGETS, start=1):
        card.loc[(card.R_families == "max") & (card.R_within <= raw / divisor), "target"] = level
    card.drop(columns=["max_within", "max_cross"]).to_csv(OUT / "scorecard.csv")
    tiers = targets(card)
    tiers.to_csv(OUT / "targets.csv", index=False)

    show = ["R_families", "R_within", "R_cross", "eer_within", "path_dev", "shape_dev", "speed_r", "mk_rho",
            "kin_rho", "tp_rel_err", "task_acc", "ci_overlap_all", "preserved", "reversed", "dominated"]
    print(card[[c for c in show if c in card]].round(3).to_string())
    print(tiers.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
