"""Tables for results/phase10/PHASE10_FILL_SUMMARY.md (RUN_PROMPT_1206 summary 3, 2026-12-06). Reads result files only.

Part A, Findlater (runs 1-2, adaptive FCN filled in): handoff_split_R.csv (before) vs handoff_split_R_v2.csv (after),
  for every row whose set of families changed: R (split rule: per-split maximum over the families run, mean of the
  five splits), the upper limit of the 95% t-interval, the same with the four F4 families only, the number of splits in
  which the FCN (k = 25 or all) gives the maximum, and the level met by the upper limit before and after
  (33 / 20 / 9 %, thresholds alone for "before", since F4 did not hold then). Part A2: the FCN Top-1 of the fill
  runs (k = 25 and all, within and cross, EER) next to the strongest other family, and jitter40's per-split R.
Part B, Buffalo and Bogazici (run 3, CCS added): scorecard_longterm_ccs_<dataset>.csv, three-family vs four-family R,
  upper limits, levels and the number of splits in which CCS gives the maximum (main and secondary risk columns).
Prints markdown tables; writes nothing.
Usage: uv run python -I -W ignore scripts/phase10_fill_summary.py [--part A|B]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P10 = ROOT / "results" / "phase10"
LEVELS = (33.0, 20.0, 9.0)
COLS = {"buffalo": ("R_4w", "R_8w"), "bogazici": ("R_over14d", "R_1to3d")}  # main column first


def level(upper: float) -> str:
    met = [f"{v:g}" for v in LEVELS if upper <= v]
    return met[-1] if met else "-"


def lv(x) -> str:
    return "-" if pd.isna(x) or str(x) == "" else f"{float(x):g}"


def md(frame: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, frame.columns)) + " |"
    sep = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |"
            for r in frame.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def part_a() -> None:
    old = pd.read_csv(P10 / "handoff_split_R.csv").set_index(["condition", "splits"])
    new = pd.read_csv(P10 / "handoff_split_R_v2.csv").set_index(["condition", "splits"])
    changed = [i for i in new.index if i not in old.index or old.at[i, "families_run"] != new.at[i, "families_run"]]
    rows = []
    for i in changed:
        o, n = old.loc[i], new.loc[i]
        fcn_all = sum(f in ("fcn", "fcn_all") for f in n.split_R_argmax.split())
        fcn_f4 = sum(f == "fcn" for f in n.split_R_f4_argmax.split())
        rows.append({"condition": i[0], "splits": i[1], "R before": o.split_R_mean, "R after": n.split_R_mean,
                     "upper before": o.split_R_upper, "upper after": n.split_R_upper,
                     "R F4": n.split_R_f4_mean, "upper F4": n.split_R_f4_upper,
                     "FCN max (all fam.)": fcn_all, "FCN max (F4)": fcn_f4,
                     "level before": level(o.split_R_upper), "level after": lv(n.level_upper) if n.f4 else "n/a",
                     "level F4": lv(n.level_upper_f4) if n.f4 else "n/a"})
    table = pd.DataFrame(rows)
    print(f"## Part A: Findlater rows whose families changed ({len(table)})\n")
    print(md(table))
    moved = table[(table["R before"] != table["R after"]) | (table["upper before"] != table["upper after"])]
    print(f"\nrows whose R or upper limit changed: {', '.join(moved.condition) or 'none'}")
    cross = table[table["level before"] != table["level after"]]
    print(f"rows whose level changed: {', '.join(cross.condition) or 'none'}")
    counts = new[new.f4].level_upper.map(lv).value_counts()
    print(f"\nall {len(new)} rows: F4 holds for {int(new.f4.sum())}; levels (all families) {counts.to_dict()}\n")
    met = new[new.f4 & (new.level_upper.map(lv) != "-")].reset_index()
    met = met[["condition", "splits", "split_R_mean", "split_R_upper", "level_upper", "split_R_f4_upper",
               "level_upper_f4"]].assign(level_upper=lambda d: d.level_upper.map(lv),
                                         level_upper_f4=lambda d: d.level_upper_f4.map(lv))
    print(md(met))


def part_a_fcn() -> None:
    """FCN Top-1 of the fill runs next to the strongest other family (handoff_split_risk_v2.csv, splits 1-5)."""
    old = pd.read_csv(P10 / "handoff_split_R.csv")
    filled = old[~old.families_run.str.contains("fcn") & (old.splits == "1-5")].condition.tolist()
    long = pd.read_csv(P10 / "handoff_split_risk_v2.csv")
    long = long[long.condition.isin(filled) & (long.splits == "1-5")]
    mean = long.groupby(["condition", "family", "side"]).top1.mean().unstack(["side", "family"])
    eer = long[long.side == "within"].groupby(["condition", "family"]).eer.mean().unstack()
    others = ["lda", "ccs", "neural", "filter_raw"]
    rows = []
    for cond in filled:
        w = mean.loc[cond, "within"]
        best = w[[f for f in others if f in w.dropna().index]].idxmax()
        fcn_best = max(w["fcn"], w["fcn_all"])
        rows.append({"condition": cond, "FCN k25 within": w["fcn"], "FCN all within": w["fcn_all"],
                     "FCN k25 cross": mean.loc[cond, ("cross", "fcn")],
                     "FCN all cross": mean.loc[cond, ("cross", "fcn_all")],
                     "FCN k25 EER within": eer.loc[cond, "fcn"],
                     "strongest other (within)": best, "its Top-1": float(w[best]),
                     "FCN best - other": float(fcn_best - w[best])})
    print(f"\n## Part A2: FCN Top-1 (%) of the fill runs, mean of splits 1-5 ({len(rows)} conditions)\n")
    print(md(pd.DataFrame(rows)))
    for cond in ("jitter40",):
        o = old.set_index("condition").loc[cond]
        n = pd.read_csv(P10 / "handoff_split_R_v2.csv").query("splits == '1-5'").set_index("condition").loc[cond]
        print(f"\n{cond} per-split R before: {[round(float(o[f"R_split{i}"]), 2) for i in range(1, 6)]} ({o.split_R_argmax})")
        print(f"{cond} per-split R after:  {[round(float(n[f"R_split{i}"]), 2) for i in range(1, 6)]} ({n.split_R_argmax})")


def part_b() -> None:
    for dataset, cols in COLS.items():
        card = pd.read_csv(P10 / f"scorecard_longterm_ccs_{dataset}.csv", index_col=0)
        print(f"\n## Part B: {dataset} (main risk {cols[0]})\n")
        for col in cols:
            t = pd.DataFrame({"condition": card.index,
                              "R 3 fam.": card[f"{col}_3fam"], "upper 3 fam.": card[f"{col}_3fam_upper"],
                              "CCS": card[f"{col}_ccs"], "R 4 fam.": card[col], "upper 4 fam.": card[f"{col}_upper"],
                              "CCS max splits": card[f"{col}_ccs_max_splits"].astype(int),
                              "level 3 fam. (thresholds)": card[f"{col}_3fam_level_upper"].map(lv),
                              "level 4 fam.": card[f"{col}_level_upper"].map(lv),
                              "F4": card[f"{col}_f4"]})
            print(f"### {col}\n")
            print(md(t))
            moved = t[t["CCS max splits"] > 0]
            print(f"\nCCS gives the maximum in at least one split: {', '.join(moved.condition) or 'none'}")
            cross = t[t["level 3 fam. (thresholds)"] != t["level 4 fam."]]
            print(f"level changed: {', '.join(cross.condition) or 'none'}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B"], nargs="+", default=["A", "B"])
    a = ap.parse_args()
    if "A" in a.part:
        part_a()
        part_a_fcn()
    if "B" in a.part:
        part_b()


if __name__ == "__main__":
    main()
