"""Long-term scorecards with CCS as a fourth attacker family (RUN_PROMPT_1206 summary 2, 2026-12-06).

From scorecard_longterm.py / phase10_longterm_summary.py, with new output names. Rows: every row of the long-term
scorecards (scorecard_longterm.NAMES, K = 4 + 8 Hz from the k4d8 runs, the three tolerance points). Per risk column
(Buffalo R_4w, R_8w; Bogazici R_1to3d, R_over14d) and split:
  R3  maximum over neural, FCN and LDA (the existing rule; must reproduce the existing scorecards, else stop)
  R4  maximum over neural, FCN, LDA and the adaptive CCS 2011 multi-class SVM (results/phase7/<dataset>_ccs_seed*.csv)
R3 is also given with its upper limit and the level its upper limit would meet by the thresholds alone (_3fam_upper,
_3fam_level_upper; for comparison only, since F4 does not hold without CCS).
Then the mean over splits 1-5, the 95% t half-width and the upper limit, the family that sets R4 in each split, and
the absolute level met by the R4 upper limit (33 / 20 / 9 %, Mac rule of 2026-12-06; assigned only when all four
families were run). L1 and kin_rho are joined from the existing long-term scorecards (unchanged).
Outputs (refuse to overwrite): results/phase10/scorecard_longterm_ccs_<dataset>.csv
Usage: uv run python -I -W ignore scripts/phase10_longterm_ccs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from scorecard_longterm import NAMES, SETUP, load  # noqa: E402

P7, P10 = ROOT / "results" / "phase7", ROOT / "results" / "phase10"
POINTS = ["tol_e0_d0.2_s0.075", "tol_e0_d0_s0.075", "tol_e0_d0.3_s0"]
SEEDS = [1, 2, 3, 4, 5]
FAM3, CCS = ["neural", "fcn", "lda"], "ccs2011_mcsvm"
LEVELS = (33.0, 20.0, 9.0)
NAMES_ALL = NAMES | {("combo", 1.0): "k4_down8"}


def hw(v: np.ndarray) -> float:
    return float(stats.t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v)))


def level(upper: float, ok: bool) -> str:
    met = [f"{v:g}" for v in LEVELS if upper <= v]
    return met[-1] if ok and met else ""


def named(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["condition"] = [m if m in POINTS else NAMES_ALL.get((m, float(s)))
                          for m, s in zip(frame.method, frame.strength, strict=True)]
    return frame[frame.condition.notna()]


def main() -> None:
    outs = {d: P10 / f"scorecard_longterm_ccs_{d}.csv" for d in SETUP}
    for path in outs.values():
        if path.exists():
            raise SystemExit(f"{path.name} exists; not overwriting")
    for dataset, (patterns, columns, main_col) in SETUP.items():
        old = pd.concat([load(patterns),
                         named(pd.concat([pd.read_csv(P7 / f"{dataset}_k4d8_seed{s}.csv") for s in SEEDS])),
                         named(pd.concat([pd.read_csv(P7 / f"{dataset}_tol_seed{s}.csv") for s in SEEDS]))],
                        ignore_index=True)
        ccs = named(pd.concat([pd.read_csv(P7 / f"{dataset}_ccs_seed{s}.csv") for s in SEEDS], ignore_index=True))
        if set(ccs.attacker) != {CCS}:
            raise SystemExit(f"{dataset}: unexpected attackers in the CCS run {sorted(set(ccs.attacker))}")
        both = pd.concat([old, ccs], ignore_index=True)
        ref = pd.read_csv(P10 / f"gap_longterm_scorecard_{dataset}.csv", index_col=0)  # all rows, K = 4 + 8 Hz and points
        card = pd.DataFrame(index=[n for n in [*NAMES.values(), "k4_down8", *POINTS] if n in set(old.condition)])
        for col, (protocol, group) in columns.items():
            part = both[(both.protocol == protocol) & (both.group == group)]
            per = part.groupby(["condition", "attacker", "seed"]).top1.mean().mul(100).unstack("attacker")
            r3s = per[FAM3].max(axis=1)
            r3 = r3s.groupby("condition").mean()
            gap = (r3.reindex(ref.index) - ref[col]).abs().max()
            print(f"check {dataset} {col}: three-family R vs existing scorecards, max |diff| {gap:.2e}", flush=True)
            if not gap < 1e-9:
                raise SystemExit(f"{dataset} {col}: three-family R does not reproduce the existing scorecards")
            fams = [*FAM3, CCS]
            r4 = per[fams].max(axis=1)
            for cond in card.index:
                v = r4.loc[cond]
                ok = per.loc[cond][fams].notna().all(axis=None) and len(v) == len(SEEDS)
                v3 = r3s.loc[cond].to_numpy()
                card.loc[cond, f"{col}_3fam"] = r3[cond]
                card.loc[cond, f"{col}_3fam_upper"] = v3.mean() + hw(v3)
                card.loc[cond, f"{col}_3fam_level_upper"] = level(v3.mean() + hw(v3), True)  # thresholds only
                card.loc[cond, f"{col}_ccs"] = per.loc[cond][CCS].mean()
                card.loc[cond, col] = v.mean()
                card.loc[cond, f"{col}_hw"] = hw(v.to_numpy())
                card.loc[cond, f"{col}_upper"] = v.mean() + hw(v.to_numpy())
                card.loc[cond, f"{col}_split_argmax"] = " ".join(per.loc[cond][fams].idxmax(axis=1))
                card.loc[cond, f"{col}_ccs_max_splits"] = int((per.loc[cond][fams].idxmax(axis=1) == CCS).sum())
                card.loc[cond, f"{col}_f4"] = bool(ok)
                card.loc[cond, f"{col}_level_upper"] = level(v.mean() + hw(v.to_numpy()), bool(ok))
                for s, x in v.items():
                    card.loc[cond, f"{col}_split{s}"] = x
        card = card.join(ref[["path_dev", "shape_dev", "speed_r", "kin_rho"]])
        card.index.name = "condition"
        card.to_csv(outs[dataset])
        show = [c for c in card.columns if c in (main_col, f"{main_col}_3fam", f"{main_col}_ccs", f"{main_col}_upper",
                                                  f"{main_col}_ccs_max_splits", f"{main_col}_level_upper")]
        print(f"== {dataset} (main risk {main_col})\n{card[show].round(2).to_string()}", flush=True)
    print(f"-> {', '.join(str(p.relative_to(ROOT)) for p in outs.values())}")


if __name__ == "__main__":
    main()
