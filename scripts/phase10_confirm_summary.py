"""Phase 10 stage 2 confirmation splits: one table per condition (2026-12-05).

Rule approved 2026-12-05 (results/phase10/PHASE10_SWEEP_SUMMARY.md): three points chosen on splits 1-5 of the
overnight sweep are measured with k0 on new splits 6-10; the 5% throughput tolerance is rechecked on the release of
every split and a point over 5% on any split is dropped (and still reported).

Inputs (results/phase10/, read only): tol_canon_risk{tag}.csv, tol_canon_tpcheck{tag}.csv,
  tol_canon_sweep_table.csv (selection-split values, for comparison).
Output (refuses to overwrite): tol_canon{tag}_table.csv (--tag _confirm, default, gives tol_canon_confirm_table.csv;
--tag _confirm2 reads tol_canon_risk_confirm2.csv and tol_canon_tpcheck_confirm2.csv, the replacement round).
Aggregation as phase10_sweep_summary.py: mean over group x repeat within a split, then mean and t half-width over the five splits (review_tables.hw); R = family maximum.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from review_tables import hw  # noqa: E402

P10 = ROOT / "results" / "phase10"
SHORT = {"findlater-within": "within", "findlater-cross": "cross"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="_confirm", help="tol_canon.py tag of the confirmation run (default _confirm; "
                        "_confirm2 = replacement round, 2026-12-05)")
    tag = parser.parse_args().tag
    out = P10 / f"tol_canon{tag}_table.csv"
    if out.exists():
        raise SystemExit(f"{out.name} exists; not overwriting")
    rows = pd.read_csv(P10 / f"tol_canon_risk{tag}.csv")
    rows["attacker"] = rows.attacker.fillna("lda")
    sizes = rows.groupby(["attacker", "seed", "condition"]).size()
    if sizes.nunique() != 1 or len(sizes) != 2 * 5 * rows.condition.nunique():
        raise SystemExit(f"incomplete run: {sizes.value_counts().to_dict()}")
    splits = rows.groupby(["condition", "attacker", "protocol", "seed"])[["top1", "eer"]].mean().reset_index()

    table = pd.DataFrame({"condition": sorted(splits.condition.unique())})
    for (attacker, protocol), part in splits.groupby(["attacker", "protocol"]):
        col = f"{attacker}_{SHORT[protocol]}"
        agg = part.groupby("condition").agg(**{col: ("top1", "mean"), f"{col}_hw": ("top1", hw),
                                               f"{col}_eer": ("eer", "mean")})
        table = table.merge(agg.reset_index(), on="condition")
    for protocol in ("within", "cross"):
        means = table[[f"{f}_{protocol}" for f in ("lda", "neural")]]
        best = means.idxmax(axis=1).str.replace(f"_{protocol}", "", regex=False)
        table[f"R_{protocol}_family"] = best
        table[f"R_{protocol}"] = means.max(axis=1)
        table[f"R_{protocol}_hw"] = [table.loc[i, f"{b}_{protocol}_hw"] for i, b in best.items()]
    per_split = splits[splits.protocol == "findlater-within"].groupby(["condition", "seed"]).top1.max().unstack("seed")
    table = table.merge(per_split.lt(per_split.loc["k0"], axis=1).sum(axis=1).rename("splits_below_k0").reset_index(),
                        on="condition")
    table["R_within_minus_k0"] = table.R_within - table.loc[table.condition == "k0", "R_within"].item()
    for seed in per_split.columns:
        table = table.merge(per_split[seed].rename(f"R_split{seed}").reset_index(), on="condition")

    tp = pd.read_csv(P10 / f"tol_canon_tpcheck{tag}.csv")
    tp_agg = tp.groupby("condition").agg(tp_min=("tp_rel_err", "min"), tp_max=("tp_rel_err", "max"),
                                         splits_over_tolerance=("within_tolerance", lambda v: int((~v).sum())))
    table = table.merge(tp_agg.reset_index(), on="condition", how="left")
    table["kept_by_rule"] = table.condition.eq("k0") | table.splits_over_tolerance.eq(0)

    sweep = pd.read_csv(P10 / "tol_canon_sweep_table.csv").set_index("condition")
    table["selection_R_within"] = table.condition.map(sweep.R_within)
    table["selection_R_within_hw"] = table.condition.map(sweep.R_within_hw)
    table["selection_tp_rel_err_split1"] = table.condition.map(sweep.tp_rel_err)
    table["preserved_split1"] = table.condition.map(sweep.preserved)
    table["reversed_split1"] = table.condition.map(sweep.reversed)

    table.to_csv(out, index=False)
    print(f"-> {out.relative_to(ROOT)} ({len(table)} conditions)")


if __name__ == "__main__":
    main()
