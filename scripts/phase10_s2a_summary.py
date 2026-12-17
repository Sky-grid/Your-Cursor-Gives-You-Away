"""Phase 10 stage 2, part A: four attacker families and L1/L2 for the three points and k0 (2026-12-05).

Splits 6-10 (confirmation splits of the approved rule). Inputs (read only):
  results/phase10/tol_canon_risk_confirm.csv, tol_canon_risk_confirm2.csv   adaptive LDA and neural encoder
      (k0 and tol_e0_d0.3_s0 from the first round, the two replacement points from the second; k0's neural values
      are taken from the first round, k0's LDA is identical in both)
  results/phase2/adaptive_lda_ccs_tol.csv        adaptive CCS 2011 (multiclass); its LDA rows must equal tol_canon's
  results/phase2/adaptive_strong_tolfcn_seed{6..10}.csv   adaptive SapiMouse FCN (k = 25 and all probe movements)
  results/phase10/tol_fidelity.csv               L1 and L2 per split
Aggregation as phase10_sweep_summary.py: mean over group x repeat within a split, then mean and t half-width over
the five splits (review_tables.hw). R = maximum over the four families at k = 25 (approved rule). FCN with all probe
movements is reported but not in R (it belongs to the strong set, not run yet for these points).
Dominance (scorecard.dominated, approved 2026-10-16): lower R_within and path_dev <=, shape_dev <=, speed_r >=; it is
evaluated here exactly as written, on the five-split means, without any tolerance.
Outputs (refuse to overwrite): results/phase10/tol_s2a_risk.csv (family x protocol x condition),
  results/phase10/tol_s2a_table.csv (one row per condition: R, families, L1, L2, dominance against k0).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from review_tables import hw  # noqa: E402

P10, P2 = ROOT / "results" / "phase10", ROOT / "results" / "phase2"
OUT_RISK, OUT_TABLE = P10 / "tol_s2a_risk.csv", P10 / "tol_s2a_table.csv"
POINTS = ["tol_e0_d0.2_s0.075", "tol_e0_d0_s0.075", "tol_e0_d0.3_s0"]
CONDS = ["k0", *POINTS]
SEEDS = [6, 7, 8, 9, 10]
SHORT = {"findlater-within": "within", "findlater-cross": "cross"}
L1 = ["path_dev_median", "shape_dev_median", "speed_r_median"]
L2 = ["endpoint_px", "mt_err_ms", "tp_rel_err", "task_acc", "kin_rho", "mk_rho"]


def per_split(frame: pd.DataFrame, family: str) -> pd.DataFrame:
    frame = frame[frame.condition.isin(CONDS) & frame.seed.isin(SEEDS)]
    out = frame.groupby(["condition", "protocol", "seed"])[["top1", "eer"]].mean().reset_index()
    return out.assign(family=family)


def main() -> None:
    for path in (OUT_RISK, OUT_TABLE):
        if path.exists():
            raise SystemExit(f"{path.name} exists; not overwriting")
    c1, c2 = (pd.read_csv(P10 / f"tol_canon_risk_{t}.csv") for t in ("confirm", "confirm2"))
    for f in (c1, c2):
        f["attacker"] = f.attacker.fillna("lda")
    tc = pd.concat([c1, c2[c2.condition != "k0"]], ignore_index=True)
    ccs = pd.read_csv(P2 / "adaptive_lda_ccs_tol.csv")
    fcn = pd.concat([pd.read_csv(P2 / f"adaptive_strong_tolfcn_seed{s}.csv") for s in SEEDS], ignore_index=True)
    fcn["condition"] = np.where(fcn.method == "canonical", "k0", fcn.method)

    # Check: the LDA of adaptive_lda_ccs_tol.csv must equal tol_canon's LDA (same releases, same splits).
    key = ["condition", "seed", "protocol", "group", "repeat"]
    both = ccs[ccs.attacker == "lda"].merge(tc[tc.attacker == "lda"], on=key, suffixes=("_ccs", "_tc"))
    diff = (both.top1_ccs - both.top1_tc).abs().max()
    print(f"check LDA adaptive_lda_ccs_tol vs tol_canon: {len(both)} rows, max |diff| {100 * diff:.4f} points",
          flush=True)
    if len(both) != 4 * 5 * 24 or not diff < 1e-12:
        raise SystemExit("LDA rows do not match tol_canon; the releases differ; stopping")

    splits = pd.concat([per_split(tc[tc.attacker == "lda"], "lda"), per_split(tc[tc.attacker == "neural"], "neural"),
                        per_split(ccs[ccs.attacker == "ccs2011_mcsvm"], "ccs"),
                        per_split(fcn[(fcn.attacker == "fcn") & (fcn.k.astype(str) == "25")], "fcn"),
                        per_split(fcn[(fcn.attacker == "fcn") & (fcn.k.astype(str) == "all")], "fcn_all")])
    sizes = splits.groupby(["family", "condition", "protocol"]).seed.nunique()
    if (sizes != 5).any() or len(sizes) != 5 * 4 * 2:
        raise SystemExit(f"incomplete: {sizes[sizes != 5].to_dict()} / {len(sizes)} groups")
    risk = splits.groupby(["family", "condition", "protocol"]).agg(
        top1=("top1", "mean"), top1_hw=("top1", hw), eer=("eer", "mean")).reset_index()
    risk.to_csv(OUT_RISK, index=False)

    table = pd.DataFrame({"condition": CONDS})
    for protocol, side in SHORT.items():
        part = risk[(risk.protocol == protocol) & (risk.family != "fcn_all")]
        wide = part.pivot(index="condition", columns="family", values="top1")
        wide_hw = part.pivot(index="condition", columns="family", values="top1_hw")
        best = wide.idxmax(axis=1)
        table[f"R_{side}"] = table.condition.map(wide.max(axis=1))
        table[f"R_{side}_family"] = table.condition.map(best)
        table[f"R_{side}_hw"] = table.condition.map({c: wide_hw.at[c, b] for c, b in best.items()})
        for family in wide.columns:
            table[f"{family}_{side}"] = table.condition.map(wide[family])
        table[f"fcn_all_{side}"] = table.condition.map(
            risk[(risk.protocol == protocol) & (risk.family == "fcn_all")].set_index("condition").top1)
    within = splits[(splits.protocol == "findlater-within") & (splits.family != "fcn_all")]
    r_split = within.groupby(["condition", "seed"]).top1.max().unstack("seed")
    table["splits_below_k0"] = table.condition.map(r_split.lt(r_split.loc["k0"], axis=1).sum(axis=1))

    fid = pd.read_csv(P10 / "tol_fidelity.csv")
    agg = fid.groupby("condition")[L1 + L2].agg(["mean", "min", "max"])
    for c in L1 + L2:
        table[c] = table.condition.map(agg[(c, "mean")])
        table[f"{c}_min"] = table.condition.map(agg[(c, "min")])
        table[f"{c}_max"] = table.condition.map(agg[(c, "max")])
    k0 = table.set_index("condition").loc["k0"]
    t = table.set_index("condition")
    table["dominates_k0"] = [bool(t.at[c, "R_within"] < k0.R_within and t.at[c, "path_dev_median"] <= k0.path_dev_median
                                  and t.at[c, "shape_dev_median"] <= k0.shape_dev_median
                                  and t.at[c, "speed_r_median"] >= k0.speed_r_median) if c != "k0" else False
                             for c in table.condition]
    for c in L1:
        table[f"{c}_minus_k0"] = table[c] - k0[c]
    table.to_csv(OUT_TABLE, index=False)
    print(f"-> {OUT_RISK.relative_to(ROOT)}, {OUT_TABLE.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
