"""Per-split residual risk and attacker coverage for the Mac hand-off (2026-12-06).

For every row of results/phase10/prior_scorecard_findlater.csv: which attacker families were run, on which splits,
and the Top-1 of each family on each split, so that an interval upper bound can be computed per defense.
Reads result files only (nothing is re-run).

Families (adaptive attackers, retrained on the released data; Top-1 in %, Findlater within and cross):
  lda, ccs       adaptive LDA and CCS 2011 SVM (adaptive_lda_ccs*.csv; Phase 10: adaptive_lda_ccs_tol.csv and
                 tol_canon_risk_confirm*.csv for LDA)
  neural         adaptive neural encoder, k = 25 (privacy_utility_seed*_{tag}.csv; Phase 10: tol_canon_risk_confirm*)
  fcn            adaptive SapiMouse FCN, k = 25 (strong-set runs, adaptive_strong*_seed*.csv)
  neural_all, neural_x2_all, fcn_all   strong set with all probe movements (adaptive_strong*_seed*.csv)
  filter_raw     MouseFaker only: the filtering attacker recovers the raw movement, so its Top-1 is raw's per-split R
Static attackers (trained on raw data) are not used, as in the approved rule (review_tables.build_card A4).
Per-split R = maximum over the R families run on that split (the families above). Two summaries per row:
  split rule      mean of the five per-split R, t half-width (95%), upper bound
  scorecard rule  the family with the highest mean, its mean, t half-width and upper bound (= the scorecard's R)
Splits: 1-5 for every row except the three tolerance points (6-10, confirmation splits); k0 is given on both.
Outputs (refuse to overwrite), results/phase10/: handoff_split_risk.csv (long), handoff_split_R.csv (per row)
Usage: uv run python -I -W ignore scripts/phase10_handoff.py
v2 (2026-12-06, RUN_PROMPT_1206 summary 1): --suffix _v2 writes handoff_split_risk_v2.csv and handoff_split_R_v2.csv.
  The FCN fill runs (adaptive_strong_fcnfill{1,2}_seed*.csv) are read like every other strong-set file of splits 1-5;
  k0's strong set on splits 6-10 (adaptive_strong_k0strong_seed*.csv) is added to the splits 6-10 rows. Extra columns
  (rule of the Mac, user decisions 2026-12-06: absolute levels 0.33, 0.2, 0.09; a defense meets a level when the upper
  limit of the 95% t-interval of R over the five splits is at or below it; family rule F4 = LDA, CCS SVM, adaptive
  FCN k = 25 and the neural encoder all run, the strong set not required):
    f4               the four families were run
    split_R_f4_*     the split rule with the four families only (mean, half-width, upper limit, per-split argmax)
    level_upper, level_upper_f4   the lowest of 33 / 20 / 9 (%) at or above the upper limit (all families run /
                     four families), "" when none; assigned only when f4
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import argparse

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from anonymize import PRIOR  # noqa: E402
from review_tables import NAMES  # noqa: E402

P2, P10 = ROOT / "results" / "phase2", ROOT / "results" / "phase10"
OUT_LONG, OUT_ROW = P10 / "handoff_split_risk.csv", P10 / "handoff_split_R.csv"
F4 = ["lda", "ccs", "neural", "fcn"]
LEVELS = (33.0, 20.0, 9.0)
TOL = ["tol_e0_d0.2_s0.075", "tol_e0_d0_s0.075", "tol_e0_d0.3_s0"]
R_FAM = ["lda", "ccs", "neural", "fcn", "neural_all", "neural_x2_all", "fcn_all", "filter_raw"]
PU_TAGS = ["full", "p3", "dst", "attr", "mid", "prior"]  # the tags the scorecard read; first one wins for a duplicate
SIDE = {"findlater-within": "within", "findlater-cross": "cross"}


def hw(v: np.ndarray) -> float:
    return float(stats.t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v)))


def name_map(card: pd.DataFrame) -> dict:
    base = pd.read_csv(ROOT / "results" / "phase8" / "scorecard.csv")
    out = {(m, float(s)): c for c, m, s in zip(base.condition, base.method, base.strength, strict=True)}
    out |= {k: v for k, v in NAMES.items()} | {(m, float(s)): c for c, (m, s) in PRIOR.items()}
    return {k: v for k, v in out.items() if v in card.index}


def per_seed(frame: pd.DataFrame, family: str) -> pd.DataFrame:
    frame = frame.assign(side=frame.protocol.map(SIDE)).dropna(subset=["side"])
    g = frame.groupby(["condition", "side", "seed"])[["top1", "eer"]].mean().reset_index()
    return g.assign(family=family, top1=100 * g.top1, eer=100 * g.eer)


def splits_1_5(card: pd.DataFrame, names: dict) -> pd.DataFrame:
    parts = []
    # neural, k = 25
    seen, rows = set(), []
    for tag in PU_TAGS:
        for f in sorted(glob.glob(str(P2 / f"privacy_utility_seed*_{tag}.csv"))):
            seed = int(Path(f).name.split("seed")[1].split("_")[0])
            for r in pd.read_csv(f).itertuples():
                key = (r.method, float(r.strength), seed)
                if key in seen or (r.method, float(r.strength)) not in names:
                    continue
                if r.method == "none" and tag != "full":
                    continue
                seen.add(key)
                cond = names[(r.method, float(r.strength))]
                for side in ("within", "cross"):
                    rows.append({"condition": cond, "side": side, "seed": seed, "family": "neural",
                                 "top1": 100 * getattr(r, f"adaptive_{side}_top1"),
                                 "eer": 100 * getattr(r, f"adaptive_{side}_eer")})
    parts.append(pd.DataFrame(rows))
    # LDA and CCS
    files = [f for f in glob.glob(str(P2 / "adaptive_lda_ccs*.csv")) if "smoke" not in f and "_tol" not in f]
    lc = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    lc = lc[lc.condition.isin(card.index) & lc.seed.between(1, 5)]
    lc = lc.drop_duplicates(["protocol", "group", "attacker", "repeat", "seed", "condition"])
    parts += [per_seed(lc[lc.attacker == "lda"], "lda"), per_seed(lc[lc.attacker == "ccs2011_mcsvm"], "ccs")]
    # strong set (adaptive attackers only)
    files = [f for f in glob.glob(str(P2 / "adaptive_strong*_seed*.csv"))
             if "smoke" not in f and "_tol" not in Path(f).name]
    st = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    st = st[st.seed.between(1, 5)].drop_duplicates(["protocol", "group", "k", "repeat", "method", "strength",
                                                    "attacker", "seed"])
    st["condition"] = [names.get((m, float(s)), "") for m, s in zip(st.method, st.strength, strict=True)]
    st = st[st.condition != ""]
    st["k"] = st.k.astype(str)
    for att, k, fam in (("fcn", "25", "fcn"), ("neural", "all", "neural_all"), ("neural_x2", "all", "neural_x2_all"),
                        ("fcn", "all", "fcn_all")):
        parts.append(per_seed(st[(st.attacker == att) & (st.k == k)], fam))
    out = pd.concat(parts, ignore_index=True).assign(splits="1-5")
    return out


def splits_6_10() -> pd.DataFrame:
    conds = ["k0", *TOL]
    c1, c2 = (pd.read_csv(P10 / f"tol_canon_risk_{t}.csv") for t in ("confirm", "confirm2"))
    for f in (c1, c2):
        f["attacker"] = f.attacker.fillna("lda")
    tc = pd.concat([c1, c2[c2.condition != "k0"]], ignore_index=True)
    tc = tc[tc.condition.isin(conds)]
    ccs = pd.read_csv(P2 / "adaptive_lda_ccs_tol.csv")

    def strong(tag: str) -> pd.DataFrame:
        f = pd.concat([pd.read_csv(P2 / f"adaptive_strong_{tag}_seed{s}.csv") for s in range(6, 11)])
        f["condition"] = np.where(f.method == "canonical", "k0", f.method)
        f["k"] = f.k.astype(str)
        return f

    fcn = strong("tolfcn")
    st = pd.concat([strong(t) for t in STRONG_610], ignore_index=True)
    parts = [per_seed(tc[tc.attacker == "lda"], "lda"), per_seed(tc[tc.attacker == "neural"], "neural"),
             per_seed(ccs[ccs.attacker == "ccs2011_mcsvm"], "ccs"),
             per_seed(fcn[(fcn.attacker == "fcn") & (fcn.k == "25")], "fcn"),
             per_seed(fcn[(fcn.attacker == "fcn") & (fcn.k == "all")], "fcn_all"),
             per_seed(st[(st.attacker == "neural") & (st.k == "all")], "neural_all"),
             per_seed(st[(st.attacker == "neural_x2") & (st.k == "all")], "neural_x2_all")]
    out = pd.concat(parts, ignore_index=True)
    return out[out.condition.isin(conds)].assign(splits="6-10")


STRONG_610 = ["tolstrong", "tolstrong2"]


def level(upper: float, ok: bool) -> str:
    met = [f"{v:g}" for v in LEVELS if upper <= v]
    return met[-1] if ok and met else ""


def main() -> None:
    global OUT_LONG, OUT_ROW  # noqa: PLW0603
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="", help="output name suffix, e.g. _v2 (adds the k0strong run and F4 columns)")
    a = ap.parse_args()
    if a.suffix:
        OUT_LONG, OUT_ROW = (P10 / f"{p.stem}{a.suffix}.csv" for p in (OUT_LONG, OUT_ROW))
        STRONG_610.append("k0strong")
    for path in (OUT_LONG, OUT_ROW):
        if path.exists():
            raise SystemExit(f"{path.name} exists; not overwriting")
    card = pd.read_csv(P10 / "prior_scorecard_findlater.csv").set_index("condition")
    names = name_map(card)
    long = pd.concat([splits_1_5(card, names), splits_6_10()], ignore_index=True)
    # MouseFaker: the filtering attacker's Top-1 is raw's per-split R
    raw = long[(long.condition == "raw") & long.family.isin(R_FAM)].groupby(["side", "seed"]).top1.max()
    for mf in ("mousefaker1", "mousefaker16"):
        long = pd.concat([long, raw.reset_index().assign(condition=mf, family="filter_raw", eer=np.nan,
                                                         splits="1-5")], ignore_index=True)
    n = long.groupby(["condition", "splits", "family", "side"]).seed.nunique()
    if (n != 5).any():
        raise SystemExit(f"a family without five splits: {n[n != 5].to_dict()}")
    long = long.sort_values(["condition", "splits", "family", "side", "seed"])
    long[["condition", "splits", "family", "side", "seed", "top1", "eer"]].to_csv(OUT_LONG, index=False)

    rows = []
    for (cond, spl), g in long[long.side == "within"].groupby(["condition", "splits"]):
        fams = [f for f in R_FAM if f in set(g.family)]
        piv = g[g.family.isin(fams)].pivot(index="seed", columns="family", values="top1")[fams]
        r = piv.max(axis=1).to_numpy()
        means = piv.mean()
        best = means.idxmax()
        row = {"condition": cond, "splits": spl, "families_run": " ".join(fams),
               "has_fcn": "fcn" in fams or "fcn_all" in fams, "has_strong_set": "neural_all" in fams,
               **{f"R_split{i + 1}": v for i, v in enumerate(r)},
               "split_R_mean": r.mean(), "split_R_hw": hw(r), "split_R_upper": r.mean() + hw(r),
               "split_R_argmax": " ".join(piv.idxmax(axis=1)),
               "card_family": best, "card_R": means[best], "card_R_hw": hw(piv[best].to_numpy()),
               "card_R_upper": means[best] + hw(piv[best].to_numpy())}
        if a.suffix:
            f4 = all(f in fams for f in F4)
            p4 = piv[[f for f in F4 if f in fams]]
            r4 = p4.max(axis=1).to_numpy()
            row |= {"f4": f4, "split_R_f4_mean": r4.mean(), "split_R_f4_hw": hw(r4),
                    "split_R_f4_upper": r4.mean() + hw(r4), "split_R_f4_argmax": " ".join(p4.idxmax(axis=1)),
                    "level_upper": level(row["split_R_upper"], f4), "level_upper_f4": level(r4.mean() + hw(r4), f4)}
        e = g[g.family.isin(["lda", "ccs", "neural", "fcn"])].groupby("family").eer.mean()
        row["eer_within_k25_min"] = e.min()
        row["scorecard_R_within"] = card.at[cond, "R_within"] if cond in card.index else np.nan
        rows.append(row)
    res = pd.DataFrame(rows)
    order = {c: i for i, c in enumerate(card.index)}
    res = res.sort_values(["condition", "splits"], key=lambda s: s.map(order) if s.name == "condition" else s)
    res.to_csv(OUT_ROW, index=False)
    # Check: the scorecard rule reproduces the scorecard's R (tolerance points: splits 6-10; others: 1-5).
    chk = res[(res.splits == "1-5") | res.condition.isin(TOL)].dropna(subset=["scorecard_R_within"])
    diff = (chk.card_R - chk.scorecard_R_within).abs()
    print(f"check scorecard R: {len(chk)} rows, max |diff| {diff.max():.3f} "
          f"(base rows' neural was rounded to 0.1 in attacker_max.csv)")
    print(chk.loc[diff > 0.06, ["condition", "card_family", "card_R", "scorecard_R_within"]].to_string(index=False))
    show = ["condition", "splits", "families_run", "split_R_mean", "split_R_upper", "card_family", "card_R",
            "card_R_upper"]
    print(res[show].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"-> {OUT_LONG.relative_to(ROOT)}, {OUT_ROW.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
