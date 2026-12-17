"""k0 with every attacker family on the confirmation splits 6-10 (run_phase10_k0strong.sh, 2026-12-06).

Adds the strong set (adaptive neural and neural_x2, all probe movements; adaptive_strong_k0strong_seed{6..10}.csv) to
k0's families on splits 6-10 (lda, ccs, neural, fcn, fcn_all from results/phase10/handoff_split_risk.csv) and puts k0
next to the three tolerance points, which already had every family there. Definitions as in phase10_handoff.py:
  per-split R = maximum over the R families of that split
  split rule      mean of the five per-split R, t half-width (95%), upper bound
  scorecard rule  the family with the highest mean, its mean, t half-width and upper bound
  eer             lowest adaptive EER at k = 25 over every family run, strong set included (D6)
Outputs (refuse to overwrite): results/phase10/k0_610_allfamilies.csv (per row), k0_610_split_risk.csv (long, new rows)
Usage: uv run python -I -W ignore scripts/phase10_k0strong_summary.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
P2, P10 = ROOT / "results" / "phase2", ROOT / "results" / "phase10"
OUT_ROW, OUT_LONG = P10 / "k0_610_allfamilies.csv", P10 / "k0_610_split_risk.csv"
TOL = ["tol_e0_d0.2_s0.075", "tol_e0_d0_s0.075", "tol_e0_d0.3_s0"]
R_FAM = ["lda", "ccs", "neural", "fcn", "neural_all", "neural_x2_all", "fcn_all"]
EER_FAM = ["lda", "ccs", "neural", "fcn", "neural_s", "neural_x2"]
SIDE = {"findlater-within": "within", "findlater-cross": "cross"}


def hw(v: np.ndarray) -> float:
    return float(stats.t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v)))


def main() -> None:
    for path in (OUT_ROW, OUT_LONG):
        if path.exists():
            raise SystemExit(f"{path.name} exists; not overwriting")
    st = pd.concat([pd.read_csv(P2 / f"adaptive_strong_k0strong_seed{s}.csv") for s in range(6, 11)],
                   ignore_index=True)
    if set(st.method) != {"canonical"} or set(st.attacker) != {"neural", "neural_x2"}:
        raise SystemExit(f"unexpected run: {sorted(set(st.method))} {sorted(set(st.attacker))}")
    st["k"] = st.k.astype(str)
    st["side"] = st.protocol.map(SIDE)
    new = []
    for att, k, fam in (("neural", "all", "neural_all"), ("neural_x2", "all", "neural_x2_all"),
                        ("neural", "25", "neural_s"), ("neural_x2", "25", "neural_x2")):
        g = st[(st.attacker == att) & (st.k == k)].groupby(["side", "seed"])[["top1", "eer"]].mean().reset_index()
        new.append(g.assign(condition="k0", splits="6-10", family=fam, top1=100 * g.top1, eer=100 * g.eer))
    new = pd.concat(new, ignore_index=True)
    if (new.groupby(["family", "side"]).seed.nunique() != 5).any():
        raise SystemExit("incomplete strong-set run")
    new[["condition", "splits", "family", "side", "seed", "top1", "eer"]].to_csv(OUT_LONG, index=False)

    old = pd.read_csv(P10 / "handoff_split_risk.csv")
    old = old[(old.splits == "6-10") & old.condition.isin(["k0", *TOL])]
    # Check (reported): the strong-set run's neural (k = 25) against tol_canon's neural on k0, same splits
    a = old[(old.condition == "k0") & (old.family == "neural") & (old.side == "within")].set_index("seed").top1
    b = new[(new.family == "neural_s") & (new.side == "within")].set_index("seed").top1
    print("k0 neural k = 25 (within), tol_canon run vs strong-set run:\n"
          f"{pd.DataFrame({'tol_canon': a, 'strong_run': b, 'diff': b - a}).round(2).to_string()}")
    # For the tolerance points, the strong-set neural/neural_x2 at k = 25 (EER only) come from the s2b files.
    def strong_k25(tag: str) -> pd.DataFrame:
        f = pd.concat([pd.read_csv(P2 / f"adaptive_strong_{tag}_seed{s}.csv") for s in range(6, 11)])
        f = f[f.k.astype(str) == "25"].assign(side=lambda d: d.protocol.map(SIDE))
        g = f.groupby(["method", "attacker", "side", "seed"])[["top1", "eer"]].mean().reset_index()
        return g.assign(condition=g.method, family=g.attacker.map({"neural": "neural_s", "neural_x2": "neural_x2"}),
                        top1=100 * g.top1, eer=100 * g.eer, splits="6-10")
    tolk25 = pd.concat([strong_k25("tolstrong"), strong_k25("tolstrong2")], ignore_index=True)
    allrows = pd.concat([old, new, tolk25[tolk25.condition.isin(TOL)]], ignore_index=True)

    rows, r_split = [], {}
    for cond in ["k0", *TOL]:
        g = allrows[(allrows.condition == cond) & (allrows.side == "within")]
        fams = [f for f in R_FAM if f in set(g.family)]
        piv = g[g.family.isin(fams)].pivot(index="seed", columns="family", values="top1")[fams]
        r = piv.max(axis=1)
        r_split[cond] = r
        best = piv.mean().idxmax()
        e = g[g.family.isin(EER_FAM)].groupby("family").eer.mean()
        rows.append({"condition": cond, "splits": "6-10", "families_run": " ".join(fams),
                     **{f"R_split{s}": r[s] for s in r.index},
                     "split_R_mean": r.mean(), "split_R_hw": hw(r.to_numpy()), "split_R_upper": r.mean() + hw(r.to_numpy()),
                     "split_R_argmax": " ".join(piv.idxmax(axis=1)), "card_family": best,
                     "card_R": piv[best].mean(), "card_R_hw": hw(piv[best].to_numpy()),
                     "card_R_upper": piv[best].mean() + hw(piv[best].to_numpy()),
                     "strong_max_mean": piv[[f for f in ("neural_all", "neural_x2_all", "fcn_all") if f in fams]]
                     .mean().max(),
                     "eer_within_min": e.min(), "eer_within_family": e.idxmin()})
    res = pd.DataFrame(rows)
    res["splits_below_k0"] = [int((r_split[c] < r_split["k0"]).sum()) if c != "k0" else np.nan for c in res.condition]
    res.to_csv(OUT_ROW, index=False)
    show = ["condition", "families_run", "split_R_mean", "split_R_hw", "split_R_upper", "card_family", "card_R",
            "strong_max_mean", "eer_within_min", "eer_within_family", "splits_below_k0"]
    print(res[show].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(res[["condition"] + [c for c in res.columns if c.startswith("R_split")]].round(2).to_string(index=False))
    print(f"-> {OUT_ROW.relative_to(ROOT)}, {OUT_LONG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
