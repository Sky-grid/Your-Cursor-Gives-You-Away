"""Phase 10 overnight sweep: one table per condition (2026-12-05).

Inputs (results/phase10/, read only):
  tol_canon_summary_sweep.csv   calibration (tp_rel_err, mt_err_ms, endpoint_px) for 125 grid points + raw + k0,
                                L3 (preserved, reversed, preserved_large) for the points within the tolerance
  tol_canon_risk_sweep.csv      first run (LDA split 1, 60 of 76 conditions; stopped when the computer was turned off)
  tol_canon_risk_sweep2.csv     resumed run (--resume-from _sweep), the remaining 700 (attacker, seed, condition)
Outputs (refuses to overwrite):
  tol_canon_sweep_splits.csv    per (condition, attacker, protocol, seed): Top-1 and EER averaged over group x repeat
  tol_canon_sweep_table.csv     per condition: calibration, L3, mean +- 95% half-width over the 5 splits per family and
                                protocol, R = family maximum (approved rule), R minus k0, splits where R is below k0
Aggregation is the one used for PHASE10_S2R_SUMMARY.md and adaptive_lda_ccs.csv: mean over group x repeat within a
split, then mean and t half-width (review_tables.hw) over the five splits. No new decision rule.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from review_tables import hw  # noqa: E402

P10 = ROOT / "results" / "phase10"
OUT_SPLITS = P10 / "tol_canon_sweep_splits.csv"
OUT_TABLE = P10 / "tol_canon_sweep_table.csv"
NAME = re.compile(r"tol_e([\d.]+)_d([\d.]+)_s([\d.]+)$")
SHORT = {"findlater-within": "within", "findlater-cross": "cross"}


def risk_rows() -> pd.DataFrame:
    parts = [pd.read_csv(P10 / f"tol_canon_risk_{t}.csv") for t in ("sweep", "sweep2")]
    frame = pd.concat(parts, ignore_index=True)
    frame["attacker"] = frame.attacker.fillna("lda")
    key = ["attacker", "seed", "condition", "protocol", "group", "repeat"]
    if frame.duplicated(key).any():
        raise SystemExit("duplicate risk rows across _sweep and _sweep2")
    per_run = frame.groupby(["attacker", "seed", "condition"]).size()
    if per_run.nunique() != 1:
        raise SystemExit(f"uneven rows per (attacker, seed, condition): {per_run.value_counts().to_dict()}")
    return frame


def check_s2r(splits: pd.DataFrame) -> None:
    """LDA is deterministic: the two reduced stage-2 points and k0 must match tol_canon_risk_s2r.csv exactly."""
    old = pd.read_csv(P10 / "tol_canon_risk_s2r.csv")
    old["attacker"] = old.attacker.fillna("lda")
    old = old.groupby(["condition", "attacker", "protocol", "seed"]).top1.mean().rename("old").reset_index()
    both = old.merge(splits, on=["condition", "attacker", "protocol", "seed"])
    for attacker, part in both.groupby("attacker"):
        print(f"s2r check {attacker}: {len(part)} splits, max |diff| {100 * (part.old - part.top1).abs().max():.3f} points")


def main() -> None:
    for path in (OUT_SPLITS, OUT_TABLE):
        if path.exists():
            raise SystemExit(f"{path.name} exists; not overwriting")
    rows = risk_rows()
    splits = rows.groupby(["condition", "attacker", "protocol", "seed"])[["top1", "eer"]].mean().reset_index()
    check_s2r(splits)

    summary = pd.read_csv(P10 / "tol_canon_summary_sweep.csv")
    table = summary[summary.condition.isin(splits.condition.unique())].copy()
    grid = table.condition.str.extract(NAME).astype(float)
    table[["se_px", "sd", "ss"]] = grid.to_numpy()
    for (attacker, protocol), part in splits.groupby(["attacker", "protocol"]):
        tag = f"{attacker}_{SHORT[protocol]}"
        agg = part.groupby("condition").agg(**{f"{tag}": ("top1", "mean"), f"{tag}_hw": ("top1", hw),
                                               f"{tag}_eer": ("eer", "mean"), f"{tag}_n": ("seed", "nunique")})
        table = table.merge(agg.reset_index(), on="condition", how="left")

    families = ["lda", "neural"]
    for protocol in ("within", "cross"):
        means = table[[f"{f}_{protocol}" for f in families]]
        best = means.idxmax(axis=1).str.replace(f"_{protocol}", "", regex=False)
        table[f"R_{protocol}_family"] = best
        table[f"R_{protocol}"] = means.max(axis=1)
        table[f"R_{protocol}_hw"] = [table.loc[i, f"{b}_{protocol}_hw"] for i, b in best.items()]

    # Per-split R (family maximum within each split) against k0's per-split R on the same split.
    within = splits[splits.protocol == "findlater-within"]
    per_split = within.groupby(["condition", "seed"]).top1.max().unstack("seed")
    below = per_split.lt(per_split.loc["k0"], axis=1)
    table = table.merge(below.sum(axis=1).rename("splits_below_k0").reset_index(), on="condition", how="left")
    table["R_within_minus_k0"] = table.R_within - table.loc[table.condition == "k0", "R_within"].item()

    splits.to_csv(OUT_SPLITS, index=False)
    table.to_csv(OUT_TABLE, index=False)
    print(f"-> {OUT_SPLITS.relative_to(ROOT)} ({len(splits)} rows)")
    print(f"-> {OUT_TABLE.relative_to(ROOT)} ({len(table)} conditions)")


if __name__ == "__main__":
    main()
