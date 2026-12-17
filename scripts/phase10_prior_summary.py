"""Published protection methods as baselines (run_phase10_prior.sh, 2026-12-05): their rows in the Findlater scorecard.

The rows are built exactly as review_tables.build_card builds the combination and mid-rate rows (approved rules):
  R    maximum of the adaptive LDA, CCS 2011 SVM (adaptive_lda_ccs_prior.csv) and neural encoder (privacy_utility
       _prior files; k = 25), mean over splits 1-5 with t half-width; EER the lowest of the three (D6 without strong set)
  L1, mk_rho      results/phase8/fidelity_prior.csv (mk_rho: mean of the seven, an undefined value counted as 0)
  kin_rho         privacy_utility, four correlations, an undefined one counted as 0 (D1)
  L3              results/phase8/conclusions_prior.csv (ci_overlap_all, preserved)
MouseFaker keeps every real event at the even positions of its release (anonymize.mousefaker), so the filtering
attacker approved with it (drop the inserted events, release[0::2]) recovers the raw movement exactly and has the
raw-data risk. Its R is therefore max(measured R, raw R); the measured value is kept in R_within_measured.
Base table: results/phase10/gap_scorecard_findlater.csv (scorecard v3 + Phase 10 points + 1 Hz strong set). Dominance,
target levels and the target table are recomputed on all rows (scorecard.dominated / targets), with the margins.
Outputs (refuse to overwrite), results/phase10/: prior_scorecard_findlater.csv, prior_targets_findlater.csv,
  prior_targets_margins.csv
Usage: uv run python -I -W ignore scripts/phase10_prior_summary.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import review_tables as rt  # noqa: E402
from anonymize import PRIOR, mousefaker  # noqa: E402
from review_tables import hw  # noqa: E402
from scorecard import PRESERVATION, TARGETS, dominated, targets  # noqa: E402

RES, P10 = ROOT / "results", ROOT / "results" / "phase10"
OUTS = [P10 / n for n in ("prior_scorecard_findlater.csv", "prior_targets_findlater.csv", "prior_targets_margins.csv")]
MK = ["tre", "tac", "mdc", "odc", "mv", "me", "mo"]
EXTRA = ["mt_err_ms", "tp_rel_err", "task_acc", "endpoint_px"]


def main() -> None:
    for path in OUTS:
        if path.exists():
            raise SystemExit(f"{path.name} exists; not overwriting")
    # Check: the filtering attacker's premise on real movements (every other release event is the raw one).
    from privacy_utility import windows  # noqa: PLC0415
    raw, _meta = windows()
    rng = np.random.default_rng(1)
    for t, x, y in raw[:2000]:
        rt_, rx, ry = mousefaker(t, x, y, 16.0, rng)
        if not (np.array_equal(rt_[0::2], t) and np.array_equal(rx[0::2], x) and np.array_equal(ry[0::2], y)):
            raise SystemExit("mousefaker release[0::2] is not the raw movement; stopping")
    print("check: mousefaker release[0::2] equals the raw movement (2000 Findlater windows)", flush=True)

    card = pd.read_csv(P10 / "gap_scorecard_findlater.csv").set_index("condition")
    lookup = {v: k for k, v in PRIOR.items()}
    neural = rt.neural_per_seed(zero=True, tags=("prior",))
    neural = neural[neural.method != "none"].copy()
    neural["condition"] = [lookup[(m, float(s))] for m, s in zip(neural.method, neural.strength, strict=True)]
    lc = pd.read_csv(RES / "phase2" / "adaptive_lda_ccs_prior.csv")
    lc["side"] = lc.protocol.str.replace("findlater-", "")
    lc = lc.groupby(["condition", "side", "attacker", "seed"])[["top1", "eer"]].mean().reset_index()
    fid = pd.read_csv(RES / "phase8" / "fidelity_prior.csv").set_index("condition")
    l3 = pd.read_csv(RES / "phase8" / "conclusions_prior.csv").set_index("condition")
    raw_r = {side: card.at["raw", f"R_{side}"] for side in ("within", "cross")}

    rows = []
    for name in PRIOR:
        c = neural[neural.condition == name]
        if len(c) != 5 or (lc.condition == name).sum() != 2 * 2 * 5:
            raise SystemExit(f"{name}: incomplete runs ({len(c)} neural seeds)")
        row = {"condition": name, "splits": "1-5", "R_families": "max"}
        for side in ("within", "cross"):
            cand = {"neural": (100 * c[f"adaptive_{side}_top1"].mean(), hw(100 * c[f"adaptive_{side}_top1"]))}
            eers = {"neural": 100 * c[f"adaptive_{side}_eer"].mean()}
            for att, label in (("lda", "lda"), ("ccs2011_mcsvm", "ccs")):
                v = lc[(lc.condition == name) & (lc.side == side) & (lc.attacker == att)]
                cand[label] = (100 * v.top1.mean(), hw(100 * v.top1))
                eers[label] = 100 * v.eer.mean()
            arg = max(cand, key=lambda k: cand[k][0])
            row |= {f"R_{side}": cand[arg][0], f"R_{side}_hw": cand[arg][1], f"argmax_{side}": arg,
                    f"R_{side}_measured": cand[arg][0], **{f"{k}_{side}": v[0] for k, v in cand.items()}}
            low = min(eers, key=eers.get)
            row |= {f"eer_{side}": eers[low], f"argmin_eer_{side}": low}
            if name.startswith("mousefaker") and raw_r[side] > row[f"R_{side}"]:
                row |= {f"R_{side}": raw_r[side], f"R_{side}_hw": card.at["raw", f"R_{side}_hw"],
                        f"argmax_{side}": "filter->raw"}
        f = fid.loc[name]
        row |= {"path_dev": f.path_dev_median, "shape_dev": f.shape_dev_median, "speed_r": f.speed_r_median,
                "mk_rho": f[[f"mk_rho_{m}" for m in MK]].fillna(0.0).mean(), "kin_rho": c.kin_rho.mean(),
                "ci_overlap_all": l3.at[name, "ci_overlap_all"], "preserved": l3.at[name, "preserved"],
                **{e: c[e].mean() for e in EXTRA}}
        rows.append(row)
    new = pd.DataFrame(rows).set_index("condition")
    out = pd.concat([card, new])
    out["dominated_gap"], out["target_gap"] = out.dominated, out.target
    out["dominated"] = dominated(out)
    raw = float(out.at["raw", "R_within"])
    out["target"] = 0
    for level, divisor in enumerate(TARGETS, start=1):
        out.loc[out.R_within <= raw / divisor, "target"] = level
    pool = out.index[out.R_families == "max"]
    out["dominated_by"] = [" ".join(b for b in pool if b != a and out.at[b, "R_within"] < out.at[a, "R_within"]
                                    and out.at[b, "path_dev"] <= out.at[a, "path_dev"]
                                    and out.at[b, "shape_dev"] <= out.at[a, "shape_dev"]
                                    and out.at[b, "speed_r"] >= out.at[a, "speed_r"]) for a in out.index]
    tiers = targets(out)
    margins = []
    for level, divisor in enumerate(TARGETS, start=1):
        part = out[(out.R_families == "max") & (out.R_within <= raw / divisor)]
        for m, higher in PRESERVATION.items():
            order = part[m].sort_values(ascending=not higher, kind="stable")
            margins.append({"target": level, "measure": m, "best": order.index[0], "best_value": order.iloc[0],
                            "runner_up": order.index[1] if len(order) > 1 else "",
                            "gap": abs(order.iloc[0] - order.iloc[1]) if len(order) > 1 else np.nan})
    out.reset_index().rename(columns={"index": "condition"}).to_csv(OUTS[0], index=False)
    tiers.to_csv(OUTS[1], index=False)
    pd.DataFrame(margins).to_csv(OUTS[2], index=False)

    show = ["R_within", "R_within_hw", "argmax_within", "R_within_measured", "eer_within", "path_dev", "shape_dev",
            "speed_r", "mk_rho", "kin_rho", "ci_overlap_all", "preserved", "mt_err_ms", "dominated", "target",
            "dominated_by"]
    print(out.loc[list(PRIOR), show].to_string(float_format=lambda v: f"{v:.4g}"), flush=True)
    changed = [c for c in card.index if out.at[c, "dominated"] != card.at[c, "dominated"]
               or out.at[c, "target"] != card.at[c, "target"]]
    print(f"changed verdicts of existing rows: {changed}", flush=True)
    for c in changed:
        print(f"  {c}: dominated {card.at[c, 'dominated']} -> {out.at[c, 'dominated']} by {out.at[c, 'dominated_by']}")
    print(tiers.round(3).to_string(index=False), flush=True)
    print(f"-> {', '.join(str(p.relative_to(ROOT)) for p in OUTS)}", flush=True)


if __name__ == "__main__":
    main()
