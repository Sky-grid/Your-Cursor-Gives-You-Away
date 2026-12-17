"""Phase 10 coverage gaps (run_phase10_gaps.sh, 2026-12-05): summary of the three runs. Nothing new is defined: each part
uses the approved table of its dataset.

1. Long-term (Bogazici, Buffalo): K = 4 + 8 Hz (combo 1) added to the long-term scorecards, next to the three Phase 10
   points (scorecard_longterm.py framework: R = max of neural, FCN, LDA per split, mean over splits 1-5; L1 and
   kin_rho from fidelity_multi.py; dominance and risk targets as scorecard_longterm.dominated / targets).
   Checks (stop if one fails): without the new rows R/EER reproduce results/phase9/scorecard_<dataset>.csv; the
   session point's L1 in gap_fidelity_multi.csv equals tol_fidelity_multi.csv.
2. SapiMouse: 2 Hz, K = 4 + 8 Hz and the session point added to the SapiMouse risk table (review_tables.py sapimouse:
   R = max of adaptive LDA and adaptive neural encoder, splits 1-3), with the privacy_free.py utility columns and L1 /
   kin_rho on SapiMouse and DFL (fidelity_multi.py measures). Check: the existing conditions reproduce
   results/review/sapimouse_lda_vs_neural.csv. No dominance or target table exists for SapiMouse; none is made here.
3. Findlater, 1 Hz: the strong set (adaptive neural, neural_x2, FCN; all probe movements for R, k = 25 for EER, as
   review_tables.build_card) enters 1 Hz's R and EER in results/phase10/scorecard_tol.csv; dominance, target levels and
   the target table are recomputed (scorecard.dominated / targets). review_tables.NAMES has no name for downsample_low 1,
   so its strong-set rows are read under strong_table's fallback name downsample_low_1.
Outputs (never overwritten; a part whose outputs exist is skipped), results/phase10/: gap_longterm_scorecard_<dataset>.csv, gap_longterm_targets_<dataset>.csv,
  gap_sapimouse.csv, gap_freeuse_fidelity.csv, gap_scorecard_findlater.csv, gap_targets_findlater.csv
Usage: uv run python -I -W ignore scripts/phase10_gaps_summary.py
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import review_tables as rt  # noqa: E402
import scorecard_longterm as lt  # noqa: E402
from review_tables import hw  # noqa: E402
from scorecard import TARGETS, dominated, targets  # noqa: E402

RES = ROOT / "results"
P2, P7, P9, P10 = RES / "phase2", RES / "phase7", RES / "phase9", RES / "phase10"
POINTS = ["tol_e0_d0.2_s0.075", "tol_e0_d0_s0.075", "tol_e0_d0.3_s0"]
SESSION = "tol_e0_d0_s0.075"
TOL_TAGS = ("tolfcn", "tolstrong", "tolstrong2")
L1 = ["path_dev_median", "shape_dev_median", "speed_r_median", "kin_rho"]
KIN = ["kin_rho_peak_speed", "kin_rho_n_submoves", "kin_rho_max_lateral", "kin_rho_path_eff"]
PARTS = {"longterm": [P10 / f"gap_longterm_{k}_{d}.csv" for d in lt.SETUP for k in ("scorecard", "targets")],
         "sapimouse": [P10 / "gap_sapimouse.csv", P10 / "gap_freeuse_fidelity.csv"],
         "findlater": [P10 / "gap_scorecard_findlater.csv", P10 / "gap_targets_findlater.csv"]}


def dominated_by(card: pd.DataFrame, risk: str, pool: pd.Index) -> list[str]:
    return [" ".join(b for b in pool if b != a and card.at[b, risk] < card.at[a, risk]
                     and card.at[b, "path_dev"] <= card.at[a, "path_dev"]
                     and card.at[b, "shape_dev"] <= card.at[a, "shape_dev"]
                     and card.at[b, "speed_r"] >= card.at[a, "speed_r"]) if a in pool else "" for a in card.index]


def longterm() -> None:
    fid = pd.read_csv(P9 / "fidelity_multi.csv")
    tfid = pd.read_csv(P10 / "tol_fidelity_multi.csv")
    gfid = pd.read_csv(P10 / "gap_fidelity_multi.csv")
    for dataset, (patterns, columns, main_col) in lt.SETUP.items():
        old = lt.load(patterns)
        tol = pd.concat([pd.read_csv(P7 / f"{dataset}_tol_seed{s}.csv") for s in range(1, 6)], ignore_index=True)
        tol["condition"] = tol.method
        k4 = pd.concat([pd.read_csv(P7 / f"{dataset}_k4d8_seed{s}.csv") for s in range(1, 6)], ignore_index=True)
        if set(zip(k4.method, k4.strength)) != {("combo", 1.0)} or sorted(k4.seed.unique()) != [1, 2, 3, 4, 5]:
            raise SystemExit(f"{dataset}: unexpected k4d8 runs")
        k4["condition"] = "k4_down8"

        ref = pd.read_csv(P9 / f"scorecard_{dataset}.csv", index_col=0)
        mine = lt.protection(old, columns)
        cols = [c for c in mine.columns if not c.startswith("seeds_")]
        gap = (mine.loc[ref.index, cols] - ref[cols]).abs().max().max()
        g = gfid[(gfid.dataset == dataset) & (gfid.condition == SESSION)].set_index("split")[L1]
        t = tfid[(tfid.dataset == dataset) & (tfid.condition == SESSION)].set_index("split")[L1]
        fgap = (g - t.loc[g.index]).abs().max().max()
        print(f"check {dataset}: scorecard R/EER max |diff| {gap:.2e}; session-point L1 vs tol_fidelity_multi "
              f"max |diff| {fgap:.2e}", flush=True)
        if not (gap < 1e-9 and fgap < 1e-12 and len(g) == 5):
            raise SystemExit(f"{dataset}: checks failed; stopping")

        both = pd.concat([old, tol, k4], ignore_index=True)
        card = lt.protection(both, columns)
        pres = pd.concat([fid[fid.dataset == dataset].set_index("condition")[L1],
                          tfid[(tfid.dataset == dataset) & tfid.condition.isin(POINTS)].groupby("condition")[L1].mean(),
                          gfid[(gfid.dataset == dataset) & (gfid.condition == "k4_down8")].set_index("condition")[L1]])
        card = card.join(pres.rename(columns=lambda c: c.replace("_median", "")))
        for col, (protocol, group) in columns.items():
            sub = both[(both.protocol == protocol) & (both.group == group)]
            per = sub.groupby(["condition", "attacker", "seed"]).top1.mean().mul(100)
            card[f"{col}_hw"] = per.groupby(["condition", "seed"]).max().groupby("condition").agg(hw)
            card[f"{col}_family"] = per.groupby(["condition", "attacker"]).mean().unstack("attacker").idxmax(axis=1)
        scored = card.dropna(subset=[main_col, "path_dev"])
        card["dominated"] = lt.dominated(scored, main_col).reindex(card.index, fill_value=False)
        card["dominated_by"] = dominated_by(card, main_col, scored.index)
        tiers = lt.targets(scored, main_col)
        order = [n for n in lt.NAMES.values() if n in card.index] + ["k4_down8", *POINTS]
        card.loc[order].to_csv(P10 / f"gap_longterm_scorecard_{dataset}.csv")
        tiers.to_csv(P10 / f"gap_longterm_targets_{dataset}.csv", index=False)
        show = [*columns, f"{main_col}_hw", f"{main_col}_family", "path_dev", "shape_dev", "speed_r", "kin_rho",
                "dominated", "dominated_by"]
        print(f"== {dataset} (main {main_col})\n{card.loc[order, show].round(3).to_string()}\n"
              f"{tiers.round(2).to_string(index=False)}", flush=True)


def sapimouse_table(lda: pd.DataFrame, neural: pd.DataFrame) -> pd.DataFrame:
    """review_tables.cmd_sapimouse, with the privacy_free.py utility columns (means over the same seeds)."""
    rows = []
    for (m, s), g in lda.groupby(["method", "strength"], sort=False):
        n = neural[(neural.method == m) & (neural.strength == s) & neural.seed.isin(g.seed)]
        row = {"method": m, "strength": s, "seeds": g.seed.nunique(),
               "lda_top1": 100 * g.top1.mean(), "lda_hw": 100 * hw(g.top1), "lda_eer": 100 * g.eer.mean(),
               "neural_adaptive_top1": 100 * n.adaptive_top1.mean(), "neural_hw": 100 * hw(n.adaptive_top1),
               "neural_adaptive_eer": 100 * n.adaptive_eer.mean()}
        row["R"] = max(row["lda_top1"], row["neural_adaptive_top1"])
        row["argmax"] = "lda" if row["lda_top1"] > row["neural_adaptive_top1"] else "neural"
        row["min_eer"] = min(row["lda_eer"], row["neural_adaptive_eer"])
        row |= {"neural_seeds": n.seed.nunique(), "endpoint_px": n.endpoint_px.mean(), "mt_err_ms": n.mt_err_ms.mean(),
                "kin_rho_pf": n[KIN].mean(axis=1).mean(), "kind_acc": n.kind_acc.mean()}
        rows.append(row)
    return pd.DataFrame(rows)


def sapimouse() -> None:
    def neural(pattern: str) -> pd.DataFrame:
        files = [f for f in glob.glob(str(P2 / pattern)) if "smoke" not in f]
        return pd.concat([pd.read_csv(f).assign(seed=int(Path(f).stem.split("seed")[1])) for f in files])

    old = sapimouse_table(pd.read_csv(P2 / "privacy_free_lda_sapimouse.csv"), neural("privacy_free_sapimouse_seed*.csv"))
    ref = pd.read_csv(RES / "review" / "sapimouse_lda_vs_neural.csv")
    pd.testing.assert_frame_equal(old[ref.columns].round(2).reset_index(drop=True), ref, check_dtype=False)
    print("check SapiMouse: existing conditions reproduce sapimouse_lda_vs_neural.csv", flush=True)
    new = sapimouse_table(pd.read_csv(P2 / "privacy_free_lda_sapimouse_p10.csv"), neural("privacy_free_sapimouse_p10_seed*.csv"))
    if sorted(new.neural_seeds) != [3, 3, 3] or sorted(new.seeds) != [3, 3, 3]:
        raise SystemExit("SapiMouse p10 runs incomplete")
    table = pd.concat([old, new], ignore_index=True)
    table.insert(0, "condition", [rt.NAMES.get((m, float(s)), m) for m, s in zip(table.method, table.strength, strict=True)])

    fid = pd.read_csv(P9 / "fidelity_multi.csv")
    gfid = pd.read_csv(P10 / "gap_fidelity_multi.csv")
    free = pd.concat([fid[fid.dataset.isin(["sapimouse", "dfl"])][["dataset", "condition", *L1]],
                      gfid[gfid.dataset.isin(["sapimouse", "dfl"]) & ~gfid.condition.isin(["raw", "k0"])]  # raw/k0 rows
                      .groupby(["dataset", "condition"])[L1].mean()                                         # are checks
                      .reset_index()], ignore_index=True)
    sapi = free[free.dataset == "sapimouse"].set_index("condition")
    for c in L1:
        table[f"sapimouse_{c.replace('_median', '')}"] = table.condition.map(sapi[c])
    table.to_csv(P10 / "gap_sapimouse.csv", index=False)
    free.to_csv(P10 / "gap_freeuse_fidelity.csv", index=False)
    show = ["condition", "R", "argmax", "lda_top1", "neural_adaptive_top1", "min_eer", "mt_err_ms", "kind_acc",
            "sapimouse_path_dev", "sapimouse_speed_r", "sapimouse_kin_rho"]
    print(f"== SapiMouse\n{table[show].round(3).to_string(index=False)}", flush=True)
    keep = ["raw", "down4", "down2", "down1", "k0", "k4_down8", SESSION]
    view = free[free.condition.isin(keep)].pivot(index="condition", columns="dataset", values=["path_dev_median",
                                                                                              "speed_r_median", "kin_rho"])
    print(view.round(3).to_string(), flush=True)


def findlater_down1() -> None:
    card = pd.read_csv(P10 / "scorecard_tol.csv").set_index("condition")
    strong = rt.strong_table(exclude=TOL_TAGS)
    strong = strong[strong.adaptive & (strong.condition == "downsample_low_1")]
    if sorted(strong.seeds.unique()) != [5]:
        raise SystemExit("down1 strong set incomplete")
    old = card.loc["down1"].copy()
    for side in ("within", "cross"):
        top = strong[(strong.k == "all") & (strong.side == side)]
        b = top.loc[top.top1.idxmax()]
        card.at["down1", f"strong_all_{side}"], card.at["down1", f"strong_all_{side}_attacker"] = b.top1, b.attacker
        if b.top1 > card.at["down1", f"R_{side}"]:
            card.at["down1", f"R_{side}"], card.at["down1", f"R_{side}_hw"] = b.top1, b.top1_hw
            card.at["down1", f"argmax_{side}"] = f"strong:{b.attacker}"
        s25 = strong[(strong.k == "25") & (strong.side == side)]
        e = s25.loc[s25.eer.idxmin()]
        card.at["down1", f"strong_k25_eer_{side}"] = e.eer
        if e.eer < card.at["down1", f"eer_{side}"]:
            card.at["down1", f"eer_{side}"], card.at["down1", f"argmin_eer_{side}"] = e.eer, f"strong:{e.attacker}"
    print("down1 before -> after:", {c: (old[c], card.at["down1", c]) for c in
                                     ("R_within", "argmax_within", "R_cross", "eer_within", "eer_cross")}, flush=True)
    card["dominated_tol"], card["target_tol"] = card.dominated, card.target
    card["dominated"] = dominated(card)
    raw = float(card.at["raw", "R_within"])
    card["target"] = 0
    for level, divisor in enumerate(TARGETS, start=1):
        card.loc[card.R_within <= raw / divisor, "target"] = level
    card["dominated_by"] = dominated_by(card, "R_within", card.index[card.R_families == "max"])
    tiers = targets(card)
    card.reset_index().to_csv(P10 / "gap_scorecard_findlater.csv", index=False)
    tiers.to_csv(P10 / "gap_targets_findlater.csv", index=False)
    changed = [c for c in card.index if card.at[c, "dominated"] != card.at[c, "dominated_tol"]
               or card.at[c, "target"] != card.at[c, "target_tol"]]
    print(f"changed verdicts vs scorecard_tol.csv: {changed}\n{tiers.round(3).to_string(index=False)}", flush=True)


def main() -> None:
    # A part whose outputs all exist is skipped (never overwritten); a part with only some of them stops the run.
    for name, run in (("longterm", longterm), ("sapimouse", sapimouse), ("findlater", findlater_down1)):
        there = [p.exists() for p in PARTS[name]]
        if all(there):
            print(f"{name}: outputs exist; skipped", flush=True)
            continue
        if any(there):
            raise SystemExit(f"{name}: some outputs exist ({[p.name for p in PARTS[name] if p.exists()]}); stopping")
        run()
    print("-> results/phase10/gap_*.csv", flush=True)


if __name__ == "__main__":
    main()
