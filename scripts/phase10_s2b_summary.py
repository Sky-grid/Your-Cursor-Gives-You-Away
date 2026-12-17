"""Phase 10 stage 2, part B: the strong set on the main and session points (2026-12-05).

Splits 6-10 (confirmation splits). R is recomputed under the approved rule of review_tables.build_card (A4, D6):
  R   = maximum over LDA, CCS, the adaptive neural encoder (k = 25) and the adaptive strong set with all probe
        movements (neural, neural_x2, FCN; static attackers excluded). Phase 10's four-family rule also has the
        adaptive FCN at k = 25 (part A); it stays in the maximum.
  EER = lowest adaptive EER over every family run, strong set included at k = 25 (D6).
Inputs (read only):
  results/phase10/tol_canon_risk_confirm.csv, tol_canon_risk_confirm2.csv, results/phase2/adaptive_lda_ccs_tol.csv,
  results/phase2/adaptive_strong_tolfcn_seed{6..10}.csv   part A (reloaded as in phase10_s2a_summary.py; the
                                                         aggregate must reproduce results/phase10/tol_s2a_risk.csv)
  results/phase2/adaptive_strong_tolstrong_seed{6..10}.csv  neural and neural_x2 on the two points (run_phase10_s2b.sh)
  results/phase10/tol_s2a_table.csv                     L1 and L2 (part A)
k0 has no neural or neural_x2 strong-set run on splits 6-10 (its strong set ran on splits 1-5); its R here is the
part A maximum together with the adaptive FCN on all probe movements. Dominance (scorecard.dominated): the dominating
point needs the confirmed R (all families), the dominated one does not.
Outputs (refuse to overwrite): results/phase10/tol_s2b_risk.csv, results/phase10/tol_s2b_table.csv
Part B2 (2026-12-05, "이동별 점 strong set도"): --points, --strong-tags and --out-suffix select other points, strong-set
runs and output names; the defaults are the part B run. All three points (run_phase10_s2b2.sh adds tol_e0_d0.3_s0):
  uv run python -I -W ignore scripts/phase10_s2b_summary.py --points tol_e0_d0.2_s0.075 tol_e0_d0_s0.075 tol_e0_d0.3_s0 \
      --strong-tags tolstrong tolstrong2 --out-suffix 3pt     -> tol_s2b3pt_risk.csv, tol_s2b3pt_table.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from review_tables import hw  # noqa: E402

P10, P2 = ROOT / "results" / "phase10", ROOT / "results" / "phase2"
OUT_RISK, OUT_TABLE = P10 / "tol_s2b_risk.csv", P10 / "tol_s2b_table.csv"
POINTS = ["tol_e0_d0.2_s0.075", "tol_e0_d0_s0.075"]
CONDS = ["k0", *POINTS]
SEEDS = [6, 7, 8, 9, 10]
SIDES = {"findlater-within": "within", "findlater-cross": "cross"}
K25 = ["lda", "neural", "ccs", "fcn"]                      # part A, k = 25
STRONG_ALL = ["neural_all", "neural_x2_all", "fcn_all"]    # strong set, all probe movements (enters R)
EER_K25 = ["lda", "neural", "ccs", "fcn", "neural_s", "neural_x2"]  # D6: every family run, strong set at k = 25
L1 = ["path_dev_median", "shape_dev_median", "speed_r_median"]
L2 = ["endpoint_px", "mt_err_ms", "tp_rel_err", "task_acc", "kin_rho", "mk_rho"]


def per_split(frame: pd.DataFrame, family: str) -> pd.DataFrame:
    frame = frame[frame.condition.isin(CONDS) & frame.seed.isin(SEEDS)]
    out = frame.groupby(["condition", "protocol", "seed"])[["top1", "eer"]].mean().reset_index()
    return out.assign(family=family)


def strong(tag: str) -> pd.DataFrame:
    frame = pd.concat([pd.read_csv(P2 / f"adaptive_strong_{tag}_seed{s}.csv") for s in SEEDS], ignore_index=True)
    frame["condition"] = np.where(frame.method == "canonical", "k0", frame.method)
    frame["k"] = frame.k.astype(str)
    return frame


def main() -> None:
    global POINTS, CONDS, OUT_RISK, OUT_TABLE  # noqa: PLW0603 -- per_split reads CONDS
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", nargs="+", default=POINTS)
    parser.add_argument("--strong-tags", nargs="+", default=["tolstrong"])
    parser.add_argument("--out-suffix", default="")
    args = parser.parse_args()
    POINTS, CONDS = list(args.points), ["k0", *args.points]
    OUT_RISK, OUT_TABLE = (P10 / f"tol_s2b{args.out_suffix}_{k}.csv" for k in ("risk", "table"))
    for path in (OUT_RISK, OUT_TABLE):
        if path.exists():
            raise SystemExit(f"{path.name} exists; not overwriting")
    c1, c2 = (pd.read_csv(P10 / f"tol_canon_risk_{t}.csv") for t in ("confirm", "confirm2"))
    for f in (c1, c2):
        f["attacker"] = f.attacker.fillna("lda")
    tc = pd.concat([c1, c2[c2.condition != "k0"]], ignore_index=True)
    ccs = pd.read_csv(P2 / "adaptive_lda_ccs_tol.csv")
    fcn = strong("tolfcn")
    st = pd.concat([strong(t) for t in args.strong_tags], ignore_index=True)
    if set(st.condition) != set(POINTS) or set(st.attacker) != {"neural", "neural_x2"}:
        raise SystemExit(f"unexpected strong-set run: {sorted(set(st.condition))} {sorted(set(st.attacker))}")

    def pick(frame, attacker, k):
        return frame[(frame.attacker == attacker) & (frame.k == k)]

    splits = pd.concat([
        per_split(tc[tc.attacker == "lda"], "lda"), per_split(tc[tc.attacker == "neural"], "neural"),
        per_split(ccs[ccs.attacker == "ccs2011_mcsvm"], "ccs"),
        per_split(pick(fcn, "fcn", "25"), "fcn"), per_split(pick(fcn, "fcn", "all"), "fcn_all"),
        per_split(pick(st, "neural", "25"), "neural_s"), per_split(pick(st, "neural", "all"), "neural_all"),
        per_split(pick(st, "neural_x2", "25"), "neural_x2"), per_split(pick(st, "neural_x2", "all"), "neural_x2_all")])
    sizes = splits.groupby(["family", "condition", "protocol"]).seed.nunique()
    if (sizes != 5).any():
        raise SystemExit(f"incomplete: {sizes[sizes != 5].to_dict()}")
    risk = splits.groupby(["family", "condition", "protocol"]).agg(
        top1=("top1", "mean"), top1_hw=("top1", hw), eer=("eer", "mean")).reset_index()

    # Check: part A families reproduce tol_s2a_risk.csv.
    a = pd.read_csv(P10 / "tol_s2a_risk.csv")
    both = a.merge(risk, on=["family", "condition", "protocol"], suffixes=("_a", "_b"))
    diff = (both.top1_a - both.top1_b).abs().max()
    print(f"check part A families vs tol_s2a_risk.csv: {len(both)} rows, max |diff| {diff:.2e}", flush=True)
    if len(both) != len(a[a.condition.isin(CONDS)]) or not diff < 1e-12:
        raise SystemExit("part A families do not reproduce tol_s2a_risk.csv; stopping")
    # Check (reported, not a stop): the strong-set run's neural (k = 25) against tol_canon's neural, same releases.
    nn = risk[risk.family.isin(["neural", "neural_s"])].pivot(index=["condition", "protocol"], columns="family",
                                                              values="top1").dropna()
    print("neural k = 25, tol_canon vs strong-set run (points):\n"
          f"{(100 * nn).round(2).assign(diff=lambda f: f.neural_s - f.neural).to_string()}", flush=True)
    risk.to_csv(OUT_RISK, index=False)

    table = pd.DataFrame({"condition": CONDS})
    for protocol, side in SIDES.items():
        part = risk[risk.protocol == protocol]
        top = part.pivot(index="condition", columns="family", values="top1")
        top_hw = part.pivot(index="condition", columns="family", values="top1_hw")
        eer = part.pivot(index="condition", columns="family", values="eer")
        for col in top.columns:
            table[f"{col}_{side}"] = table.condition.map(top[col])
        r_fam = [f for f in K25 + STRONG_ALL if f in top.columns]
        best = top[r_fam].idxmax(axis=1)
        table[f"R_{side}_partA"] = table.condition.map(top[K25].max(axis=1))
        table[f"R_{side}"] = table.condition.map(top[r_fam].max(axis=1))
        table[f"R_{side}_family"] = table.condition.map(best)
        table[f"R_{side}_hw"] = table.condition.map({c: top_hw.at[c, b] for c, b in best.items()})
        e_fam = [f for f in EER_K25 if f in eer.columns]
        table[f"eer_{side}"] = table.condition.map(eer[e_fam].min(axis=1))
        table[f"eer_{side}_family"] = table.condition.map(eer[e_fam].idxmin(axis=1))
    table["k0_strong_note"] = np.where(table.condition == "k0", "no neural/neural_x2 strong set on splits 6-10", "")
    within = splits[(splits.protocol == "findlater-within") & splits.family.isin(K25 + STRONG_ALL)]
    r_split = within.groupby(["condition", "seed"]).top1.max().unstack("seed")
    for s in SEEDS:
        table[f"R_split{s}"] = table.condition.map(r_split[s])
    table["splits_below_k0"] = table.condition.map(r_split.lt(r_split.loc["k0"], axis=1).sum(axis=1))

    s2a = pd.read_csv(P10 / "tol_s2a_table.csv").set_index("condition")
    keep = [c for c in s2a.columns if any(c == m or c.startswith(f"{m}_") for m in L1 + L2)]  # L1, L2 (+min/max)
    for c in keep:
        table[c] = table.condition.map(s2a[c])
    t, k0 = table.set_index("condition"), table.set_index("condition").loc["k0"]
    table["dominates_k0"] = [c != "k0" and bool(t.at[c, "R_within"] < k0.R_within
                                                and t.at[c, "path_dev_median"] <= k0.path_dev_median
                                                and t.at[c, "shape_dev_median"] <= k0.shape_dev_median
                                                and t.at[c, "speed_r_median"] >= k0.speed_r_median)
                             for c in table.condition]
    table["dominates_k0_partA"] = table.condition.map(s2a.dominates_k0)
    table.to_csv(OUT_TABLE, index=False)
    show = ["condition", "R_within_partA", "R_within", "R_within_family", "R_within_hw", "R_cross", "R_cross_family",
            "eer_within", "eer_within_family", "splits_below_k0", "dominates_k0", "dominates_k0_partA"]
    print(table[show].to_string(index=False), flush=True)
    print(f"-> {OUT_RISK.relative_to(ROOT)}, {OUT_TABLE.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
