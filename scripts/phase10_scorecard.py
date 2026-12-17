"""Phase 10: the three tolerance-canonicalization points in the Findlater scorecard and risk-target table (2026-12-05).

User request 2026-12-05 ("세 점 점수표랑 위험 목표 표에 넣어줘"). The table is the approved one (review_tables.py
final3, decisions of 2026-10-16/18 and 2026-12-01); nothing new is defined:
  - The 18 existing rows are rebuilt in memory with review_tables.build_card(approved=True, mid=True). The CSV
    scorecard_final_v3.csv is rounded to 3 decimals, too coarse for the points, whose L1 differs from k0 by 1e-5.
    The Phase 10 strong-set runs (tags tolfcn, tolstrong, tolstrong2) are excluded from strong_table, as they did not
    exist when v3 was built (tolfcn also holds k0 on splits 6-10).
    Check (stops if it fails): the rebuilt rows, rounded to 3 decimals, equal scorecard_final_v3.csv, and
    scorecard.targets on them equals targets_final_v3.csv.
  - The points are added with their confirmation-split values (splits 6-10; approved selection rule of 2026-12-05:
    headline values come from the splits not used for selection):
      R, EER     results/phase10/tol_s2b3pt_table.csv (all families incl. the strong set; R also has the FCN at k = 25)
      L1, mk_rho, kin_rho (D1)   same table (tol_fidelity.py, mean over the five releases)
      ci_overlap_all, preserved  results/phase10/tol_l3.csv (mean over the five releases)
    The other rows keep their splits 1-5 values (column `splits`). For k0 the paired comparison on splits 6-10 is in
    tol_s2b3pt_table.csv (R 10.18).
  - dominated (scorecard.dominated), target level (as build_card) and the target table (scorecard.targets) are then
    recomputed on all rows, exactly as written (no tolerance). Ties and near-ties are not resolved by any new rule; the
    margins file lists, per target and measure, the best and the runner-up and the gap between them.
Extra columns (information only, not part of the approved table): mt_err_ms, tp_rel_err, task_acc, endpoint_px
  (results/phase8/scorecard.csv for the existing rows; tol_s2b3pt_table.csv for the points).
Outputs (refuse to overwrite; not rounded): results/phase10/scorecard_tol.csv, results/phase10/targets_tol.csv,
  results/phase10/targets_tol_margins.csv
Usage: uv run python -I -W ignore scripts/phase10_scorecard.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import review_tables as rt  # noqa: E402
from scorecard import PRESERVATION, TARGETS, dominated, targets  # noqa: E402

RES, P10 = ROOT / "results", ROOT / "results" / "phase10"
OUTS = [P10 / "scorecard_tol.csv", P10 / "targets_tol.csv", P10 / "targets_tol_margins.csv"]
POINTS = ["tol_e0_d0.2_s0.075", "tol_e0_d0_s0.075", "tol_e0_d0.3_s0"]
TOL_TAGS = ("tolfcn", "tolstrong", "tolstrong2")
R_LABEL = {"lda": "lda", "ccs": "ccs", "neural": "neural", "fcn": "fcn", "neural_all": "strong:neural",
           "neural_x2_all": "strong:neural_x2", "fcn_all": "strong:fcn"}
EER_LABEL = {"lda": "lda/ccs", "ccs": "lda/ccs", "neural": "neural", "neural_s": "strong:neural",
             "neural_x2": "strong:neural_x2", "fcn": "strong:fcn"}
EXTRA = ["mt_err_ms", "tp_rel_err", "task_acc", "endpoint_px"]


def main() -> None:
    for path in OUTS:
        if path.exists():
            raise SystemExit(f"{path.name} exists; not overwriting")
    original = rt.strong_table

    def strong_table(pattern: str = "adaptive_strong*_seed*.csv", exclude: tuple[str, ...] = ()) -> pd.DataFrame:
        return original(pattern, tuple(exclude) + TOL_TAGS)

    rt.strong_table = strong_table
    card = rt.build_card(approved=True, mid=True)

    # Check: the rebuilt card and targets, written as review_tables.cmd_final3 writes them, equal the v3 files.
    def roundtrip(frame: pd.DataFrame) -> pd.DataFrame:
        return pd.read_csv(io.StringIO(frame.to_csv(index=False)))

    problems = []
    for frame, name in ((card.reset_index().round(3), "scorecard_final_v3.csv"), (targets(card).round(2),
                                                                                    "targets_final_v3.csv")):
        try:
            pd.testing.assert_frame_equal(roundtrip(frame), pd.read_csv(RES / "review" / name), check_dtype=False)
        except AssertionError as error:
            problems.append(f"{name}: {str(error)[:300]}")
    print(f"check v3 (scorecard_final_v3.csv, targets_final_v3.csv): {'equal' if not problems else problems}",
          flush=True)
    if problems:
        raise SystemExit("rebuilt rows do not reproduce scorecard_final_v3 / targets_final_v3; stopping")

    old_dom, old_target = card.dominated.copy(), card.target.copy()
    card["splits"] = "1-5"
    p8 = pd.read_csv(RES / "phase8" / "scorecard.csv").set_index("condition")
    for c in EXTRA:
        card[c] = card.index.map(p8[c]) if c in p8 else np.nan

    t = pd.read_csv(P10 / "tol_s2b3pt_table.csv").set_index("condition")
    l3 = pd.read_csv(P10 / "tol_l3.csv")
    l3 = l3[l3.condition.isin(POINTS)].groupby("condition")[["ci_overlap_all", "preserved"]].mean()
    rows = []
    for name in POINTS:
        r = t.loc[name]
        row = {"condition": name, "splits": "6-10", "R_families": "max",
               "path_dev": r.path_dev_median, "shape_dev": r.shape_dev_median, "speed_r": r.speed_r_median,
               "mk_rho": r.mk_rho, "kin_rho": r.kin_rho, "ci_overlap_all": l3.at[name, "ci_overlap_all"],
               "preserved": l3.at[name, "preserved"], **{c: r[c] for c in EXTRA}}
        for side in ("within", "cross"):
            row |= {f"R_{side}": 100 * r[f"R_{side}"], f"R_{side}_hw": 100 * r[f"R_{side}_hw"],
                    f"argmax_{side}": R_LABEL[r[f"R_{side}_family"]], f"eer_{side}": 100 * r[f"eer_{side}"],
                    f"argmin_eer_{side}": EER_LABEL[r[f"eer_{side}_family"]]}
        rows.append(row)
    out = pd.concat([card, pd.DataFrame(rows).set_index("condition")])
    out["dominated"] = dominated(out)
    raw = float(out.at["raw", "R_within"])
    out["target"] = 0
    for level, divisor in enumerate(TARGETS, start=1):
        out.loc[out.R_within <= raw / divisor, "target"] = level
    out["dominated_v3"], out["target_v3"] = old_dom, old_target
    confirmed = out.index[out.R_families == "max"]  # as scorecard.dominated: only a confirmed R can dominate
    out["dominated_by"] = [" ".join(b for b in confirmed if b != a and out.at[b, "R_within"] < out.at[a, "R_within"]
                                    and out.at[b, "path_dev"] <= out.at[a, "path_dev"]
                                    and out.at[b, "shape_dev"] <= out.at[a, "shape_dev"]
                                    and out.at[b, "speed_r"] >= out.at[a, "speed_r"]) for a in out.index]
    tiers = targets(out)

    margins = []
    for level, divisor in enumerate(TARGETS, start=1):
        part = out[(out.R_families == "max") & (out.R_within <= raw / divisor)]
        for m, higher in PRESERVATION.items():
            order = part[m].sort_values(ascending=not higher, kind="stable")
            best, second = order.index[0], (order.index[1] if len(order) > 1 else "")
            margins.append({"target": level, "measure": m, "best": best, "best_value": order.iloc[0],
                            "runner_up": second, "runner_up_value": order.iloc[1] if len(order) > 1 else np.nan,
                            "gap": abs(order.iloc[0] - order.iloc[1]) if len(order) > 1 else np.nan,
                            "tied_with_best": " ".join(order.index[(order == order.iloc[0]).to_numpy()][1:])})
    margins = pd.DataFrame(margins)

    out.reset_index().rename(columns={"index": "condition"}).to_csv(OUTS[0], index=False)
    tiers.to_csv(OUTS[1], index=False)
    margins.to_csv(OUTS[2], index=False)
    show = ["splits", "R_within", "R_within_hw", "argmax_within", "eer_within", "path_dev", "shape_dev", "speed_r",
            "mk_rho", "kin_rho", "ci_overlap_all", "preserved", "mt_err_ms", "dominated", "dominated_v3", "target",
            "target_v3"]
    print(out[show].to_string(float_format=lambda v: f"{v:.6g}"), flush=True)
    print("changed dominated:", [c for c in card.index if out.at[c, "dominated"] != old_dom[c]], flush=True)
    print(tiers.round(3).to_string(index=False), flush=True)
    print(margins[margins.target == 3].to_string(index=False, float_format=lambda v: f"{v:.6g}"), flush=True)
    print(f"-> {', '.join(str(p.relative_to(ROOT)) for p in OUTS)}", flush=True)


if __name__ == "__main__":
    main()
