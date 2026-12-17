"""Re-computations from existing results for the Section VIII review (review_1130.md); no new experiments.

Subcommands (output: results/review/<name>.csv)
  strong    A4  strong attack set (adaptive_strong_seed*.csv) recomputed per condition, attacker, probe budget and
                side; flags static (trained on raw data) vs adaptive attackers; per condition the maximum adaptive
                Top-1 at k = 25 and with all probe movements                                  -> strong_set.csv,
                                                                                                 strong_summary.csv
  eer       A5  lowest adaptive EER per scorecard condition with the strong set included (k = 25), next to the
                value in results/phase8/scorecard.csv, which leaves the strong set out          -> scorecard_eer_strong.csv
  dfl       A11 DFL linkage by gap bin for every attacker (5 splits, k = 25), with the simple mean over bins (as in
                the risk table) and the probe-weighted mean                                      -> dfl_by_gap.csv
  kinrho    A14 kinematic rho per condition, two rules for a measure that becomes constant (rho undefined):
                left out of the mean (current) or counted as 0 (the MacKenzie rule)             -> kin_rho_rules.csv
  multcomp  B11 study-conclusion counts with the 43 raw-data effects selected and re-tested after Holm or
                Benjamini-Hochberg correction within each condition (sensitivity only; not an approved rule)
                                                                                                 -> conclusions_multcomp.csv
  card      C1/C4 scorecard rows with R from every family incl. the adaptive strong set (now also K = 2, 2 Hz) and the
                four canonicalization + downsampling combinations; dominance and risk targets with the approved rules
                of scorecard.py (imported, unchanged)                        -> scorecard_review.csv, targets_review.csv
  timing    C2b strongest adaptive attacker as event-time information is added back to canonical positions
                                                                                                 -> timing_decomposition.csv
  bogazici  C5/C8 enrolment cut to 109 segments vs full; enrol1 vs enrol3 on common probe days (paired by seed)
                                                                     -> bogazici_enrolsize.csv, bogazici_commondays.csv
  sapimouse C7  adaptive LDA vs the neural adaptive attacker on the SapiMouse defenses -> sapimouse_lda_vs_neural.csv
  fx2       C9  training data vs training length (Findlater only / all data x 25 / 50 epochs), paired by split
                                                                     -> multi_fx2_summary.csv, multi_fx2_contrasts.csv
  lda       C3/C2a  summaries of review_lda.py: LDA Top-1 by feature group under raw, K = 0, 1 Hz, 4 Hz (Findlater;
                Bogazici by gap bin) and the timing-only LDA        -> lda_groups_summary.csv, interval_attacker_summary.csv
Decisions approved on 2026-12-01 (D1-D9 of review/DECISIONS_1201.md):
  final     D1, D6, D8, D9: scorecard and risk targets with the combinations, kin_rho with constant measures as 0, EER
                incl. the strong set, strong set on K = 4 + 8 Hz -> scorecard_final.csv, targets_final.csv, strong_k4d8.csv
  pause     D5  timing-only LDA at the 50 ms (main) and 100 ms (sensitivity) pause thresholds
                                                                     -> interval_threshold_sensitivity.csv
Means over seeds with 95% t half-widths. Static attackers are reported but never enter an "adaptive" maximum.

  final3    v2 + downsampling at 7 and 6 Hz (mid-rate runs) -> scorecard_final_v3.csv, targets_final_v3.csv, strong_mid.csv

Usage: uv run python -I -W ignore scripts/review_tables.py strong|eer|dfl|kinrho|multcomp|card|timing|bogazici|sapimouse|fx2|lda|final|final3|pause
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "review"
ADAPTIVE = {"neural", "neural_x2", "fcn"}
REVIEW_EXCLUDE = ("k4d8",)  # strong, eer and card show the state of the 2026-11-30 review; `final` adds D8 (k4d8)
NAMES = {("none", 0.0): "raw", ("canonical_dst", 1.0): "k1", ("canonical", 1.0): "k0", ("downsample", 4.0): "down4",
         ("canonical_events", 1.0): "events_kept", ("canonical_dst", 2.0): "k2", ("downsample_low", 2.0): "down2",
         ("canonical_events_pauses", 50.0): "events_pauses",
         ("combo", 1.0): "k4_down8", ("combo", 2.0): "k2_down8", ("combo", 3.0): "k4_down4", ("combo", 4.0): "k2_down4",
         ("downsample", 7.0): "down7", ("downsample", 6.0): "down6"}


def hw(v: pd.Series) -> float:
    v = v.dropna()
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


def save(frame: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / name, index=False)
    print(f"-> results/review/{name}")


# ---------------------------------------------------------------- A4 / A5
def strong_table(pattern: str = "adaptive_strong*_seed*.csv", exclude: tuple[str, ...] = ()) -> pd.DataFrame:
    """Strong-set results; `exclude` drops runs by --tag (e.g. ("k4d8",) keeps `card` as it was before D8)."""
    files = [f for f in glob.glob(str(RES / "phase2" / pattern))
             if "smoke" not in f and not any(f"adaptive_strong_{t}_seed" in Path(f).name for t in exclude)]
    frame = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(
        ["protocol", "group", "k", "repeat", "method", "strength", "attacker", "seed"])
    frame["condition"] = [NAMES.get((m, float(s)), f"{m}_{s:g}") for m, s in zip(frame.method, frame.strength, strict=True)]
    frame["side"] = frame.protocol.str.replace("findlater-", "")
    frame["k"] = frame.k.astype(str)
    per_seed = frame.groupby(["condition", "attacker", "k", "side", "seed"])[["top1", "eer"]].mean().reset_index()
    out = per_seed.groupby(["condition", "attacker", "k", "side"]).agg(
        top1=("top1", "mean"), top1_hw=("top1", hw), eer=("eer", "mean"), eer_hw=("eer", hw), seeds=("seed", "nunique"))
    out = (out * [100, 100, 100, 100, 1]).reset_index()
    out["adaptive"] = out.attacker.isin(ADAPTIVE)
    return out


def cmd_strong(_args) -> None:
    table = strong_table(exclude=REVIEW_EXCLUDE)
    save(table.round(2), "strong_set.csv")
    rows = []
    for (cond, side), g in table.groupby(["condition", "side"]):
        row = {"condition": cond, "side": side}
        for k in sorted(g.k.unique()):
            a = g[(g.k == k) & g.adaptive]
            s = g[(g.k == k) & ~g.adaptive]
            if len(a):
                best = a.loc[a.top1.idxmax()]
                row |= {f"max_adaptive_top1_k{k}": best.top1, f"argmax_k{k}": best.attacker,
                        f"min_adaptive_eer_k{k}": a.eer.min(), f"argmin_eer_k{k}": a.loc[a.eer.idxmin(), "attacker"]}
            if len(s):
                row[f"max_static_top1_k{k}"] = s.top1.max()
        rows.append(row)
    summary = pd.DataFrame(rows)
    save(summary.round(2), "strong_summary.csv")
    print(summary.round(1).to_string(index=False))


def cmd_eer(_args) -> None:
    card = pd.read_csv(RES / "phase8" / "scorecard.csv")
    strong = strong_table(exclude=REVIEW_EXCLUDE)
    strong = strong[strong.adaptive & (strong.k == "25")]
    best = strong.loc[strong.groupby(["condition", "side"]).eer.idxmin()].set_index(["condition", "side"])
    rows = []
    for _, r in card.iterrows():
        row = {"condition": r.condition}
        for side in ("within", "cross"):
            old = r[f"eer_{side}"]
            row[f"eer_{side}_scorecard"] = old
            if (r.condition, side) in best.index:
                b = best.loc[(r.condition, side)]
                row[f"eer_{side}_strong_k25"] = b.eer
                row[f"strong_attacker_{side}"] = b.attacker
                row[f"eer_{side}_new"] = np.nanmin([old, b.eer])
            else:
                row[f"eer_{side}_new"] = old
        rows.append(row)
    out = pd.DataFrame(rows)
    save(out.round(2), "scorecard_eer_strong.csv")
    print(out[out.filter(like="strong_k25").notna().any(axis=1)].round(1).to_string(index=False))


# ---------------------------------------------------------------- A11
def cmd_dfl(_args) -> None:
    frames = [pd.read_csv(f) for pat in ("metric_attack_split*.csv", "prior_attackers_split*.csv")
              for f in glob.glob(str(RES / "phase1" / pat))]
    frame = pd.concat(frames)
    frame = frame[(frame.dataset == "dfl") & (frame.k == 25)]
    per_seed = frame.groupby(["attacker", "group", "seed"]).agg(top1=("top1", "mean"), eer=("eer", "mean"),
                                                                probes=("probes", "mean")).reset_index()
    rows = []
    for (att, grp), g in per_seed.groupby(["attacker", "group"]):
        rows.append({"attacker": att, "group": grp, "top1": 100 * g.top1.mean(), "top1_hw": 100 * hw(g.top1),
                     "eer": 100 * g.eer.mean(), "probes_per_split": g.probes.mean(), "seeds": g.seed.nunique()})
    # all gaps: per split, simple mean over the gap bins and probe-weighted mean; then mean over splits
    for att, g in per_seed.groupby("attacker"):
        simple = g.groupby("seed").top1.mean()
        weighted = g.groupby("seed").apply(lambda s: np.average(s.top1, weights=s.probes))
        later = g[g.group != "same day"]
        simple_later = later.groupby("seed").top1.mean()
        weighted_later = later.groupby("seed").apply(lambda s: np.average(s.top1, weights=s.probes))
        for label, v in (("all bins, simple mean", simple), ("all bins, probe-weighted", weighted),
                         ("later days, simple mean", simple_later), ("later days, probe-weighted", weighted_later)):
            rows.append({"attacker": att, "group": label, "top1": 100 * v.mean(), "top1_hw": 100 * hw(v),
                         "seeds": len(v)})
    out = pd.DataFrame(rows)
    save(out.round(2), "dfl_by_gap.csv")
    print(out.pivot_table(index="group", columns="attacker", values="top1").round(1).to_string())
    print(per_seed.groupby("group").probes.mean().round(1).to_string())


# ---------------------------------------------------------------- A14
def cmd_kinrho(_args) -> None:
    kin = ["kin_rho_peak_speed", "kin_rho_n_submoves", "kin_rho_max_lateral", "kin_rho_path_eff"]
    files = [f for tag in ("full", "p3", "dst", "attr") for f in glob.glob(str(RES / "phase2" / f"privacy_utility_seed*_{tag}.csv"))]
    frame = pd.concat([pd.read_csv(f) for f in files])
    frame["rule_skip"] = frame[kin].mean(axis=1)
    frame["rule_zero"] = frame[kin].fillna(0.0).mean(axis=1)
    frame["undefined_measures"] = frame[kin].isna().sum(axis=1)
    out = frame.groupby(["method", "strength"]).agg(kin_rho_skip=("rule_skip", "mean"), kin_rho_zero=("rule_zero", "mean"),
                                                    undefined=("undefined_measures", "max")).reset_index()
    out = pd.concat([out, frame.groupby(["method", "strength"])[kin].mean().reset_index(drop=True)], axis=1)
    save(out.round(3), "kin_rho_rules.csv")
    print(out[out.undefined > 0].round(3).to_string(index=False))


# ---------------------------------------------------------------- B11
def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def bh(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    adj = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def cmd_multcomp(_args) -> None:
    eff = pd.read_csv(RES / "phase8" / "conclusion_effects.csv")
    key = ["task", "measure", "predictor"]
    base = eff[eff.condition == "raw"].set_index(key)
    rows = []
    for rule in ("none", "holm", "bh"):
        def adjust(p: pd.Series) -> pd.Series:
            v = p.fillna(1.0).to_numpy()
            return pd.Series(v if rule == "none" else (holm(v) if rule == "holm" else bh(v)), index=p.index)

        bp = adjust(base.p)
        sig = bp < 0.05
        for cond, part in eff.groupby("condition", sort=False):
            part = part.set_index(key).reindex(base.index)
            p = adjust(part.p)
            same = np.sign(part.beta) == np.sign(base.beta)
            rows.append({"rule": rule, "condition": cond, "tests": len(base), "raw_significant": int(sig.sum()),
                         "preserved": int(((p < 0.05) & same)[sig].sum()), "lost": int((p >= 0.05)[sig].sum()),
                         "reversed": int(((p < 0.05) & ~same)[sig].sum())})
    out = pd.DataFrame(rows)
    save(out, "conclusions_multcomp.csv")
    show = out[out.condition.isin(["raw", "down4", "down2", "down1", "k2", "k1", "k0", "gauss16"])]
    print(show.pivot_table(index="condition", columns="rule", values=["raw_significant", "preserved", "lost", "reversed"]).to_string())


# ---------------------------------------------------------------- C1 / C4: scorecard with K = 2, 2 Hz and combinations
KIN = ["kin_rho_peak_speed", "kin_rho_n_submoves", "kin_rho_max_lateral", "kin_rho_path_eff"]
MK = ["tre", "tac", "mdc", "odc", "mv", "me", "mo"]
COMBO_NAMES = {1.0: "k4_down8", 2.0: "k2_down8", 3.0: "k4_down4", 4.0: "k2_down4"}
# Downsampling between 8 and 4 Hz (2026-12-01, run guide run_guide_mid_rates_1201.md): read by `final3` only.
MID = {"down7": ("downsample", 7.0), "down6": ("downsample", 6.0)}
PU_TAGS = ("full", "p3", "dst", "attr")


def neural_per_seed(zero: bool = False, tags: tuple[str, ...] = PU_TAGS) -> pd.DataFrame:
    """Neural adaptive Top-1 (k = 25, 25 epochs) per method, strength and seed, from privacy_utility (as scorecard.py).
    kin_rho: mean of the four kinematic correlations; a correlation that is undefined because the measure became
    constant is left out of the mean (zero=False, as scorecard.py) or counted as 0 (zero=True, D1 approved 2026-12-01).
    tags: privacy_utility_seed*_{tag}.csv files to read (`final3` adds "mid")."""
    files = [f for tag in tags for f in glob.glob(str(RES / "phase2" / f"privacy_utility_seed*_{tag}.csv"))]
    frame = pd.concat([pd.read_csv(f) for f in files])
    frame["kin_rho"] = (frame[KIN].fillna(0.0) if zero else frame[KIN]).mean(axis=1)
    return frame


def build_card(approved: bool, mid: bool = False) -> pd.DataFrame:
    """Scorecard rows with R recomputed under the approved rules (scorecard.py `dominated`):
    R = maximum over LDA, CCS, the neural adaptive attacker and the adaptive strong set (all probe movements, static
    attackers excluded, A4). Adds the strong set on K = 2 and 2 Hz (C1) and the four combinations (C4: neural from
    privacy_utility p3, LDA/CCS from adaptive_lda_ccs_combo.csv, L1 and MacKenzie from fidelity_combo.csv).
    approved=False: the 2026-11-30 review table (`card`). approved=True (`final`, decisions of 2026-12-01):
      D1  kin_rho counts an undefined correlation (constant measure) as 0, like mk_rho
      D6  eer_within / eer_cross = lowest adaptive EER over every family run, strong set included (k = 25)
      D8  strong set on K = 4 + 8 Hz (adaptive_strong_k4d8_seed*.csv) enters R and EER
      D9  the combinations get level 3 (ci_overlap_all, preserved) from results/phase8/conclusions_combo.csv
          (conclusion_fidelity.py --tag combo)
    mid=True (`final3`, approved rules only): adds downsampling at 7 and 6 Hz, read like the combinations from
    privacy_utility_seed*_mid.csv, adaptive_strong_mid_seed*.csv, adaptive_lda_ccs_mid.csv, fidelity_mid.csv and
    conclusions_mid.csv."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from scorecard import dominated

    card = pd.read_csv(RES / "phase8" / "scorecard.csv").set_index("condition")
    amax = pd.read_csv(RES / "phase2" / "attacker_max.csv").set_index("condition")
    strong = strong_table(exclude=() if approved else REVIEW_EXCLUDE)
    strong = strong[strong.adaptive]
    top = strong[strong.k == "all"]
    best = top.loc[top.groupby(["condition", "side"]).top1.idxmax()].set_index(["condition", "side"])
    s25 = strong[strong.k == "25"]
    best_eer = s25.loc[s25.groupby(["condition", "side"]).eer.idxmin()].set_index(["condition", "side"])

    neural = neural_per_seed(zero=approved, tags=PU_TAGS + (("mid",) if mid else ()))
    kin = neural.groupby(["method", "strength"]).kin_rho.mean()
    extra = {name: ("combo", s) for s, name in COMBO_NAMES.items()} | (MID if mid else {})
    lookup = {v: k for k, v in extra.items()}
    combo = neural[[(m, float(s)) in lookup for m, s in zip(neural.method, neural.strength, strict=True)]].copy()
    combo["condition"] = [lookup[(m, float(s))] for m, s in zip(combo.method, combo.strength, strict=True)]
    tag = ("combo", "mid") if mid else ("combo",)
    lc = pd.concat([pd.read_csv(RES / "phase2" / f"adaptive_lda_ccs_{t}.csv") for t in tag])
    lc["side"] = lc.protocol.str.replace("findlater-", "")
    lc = lc.groupby(["condition", "side", "attacker", "seed"])[["top1", "eer"]].mean().reset_index()
    fid = pd.concat([pd.read_csv(RES / "phase8" / f"fidelity_{t}.csv") for t in tag]).set_index("condition")
    l3 = (pd.concat([pd.read_csv(RES / "phase8" / f"conclusions_{t}.csv") for t in tag]).query("condition != 'raw'")
          .set_index("condition") if approved else None)

    rows = []
    for name in list(amax.index) + list(extra):
        row = {"condition": name}
        for side in ("within", "cross"):
            cand, eers = {}, {}
            if name in amax.index:
                r = amax.loc[name]
                cand |= {"lda": (r[f"lda_{side}"], r[f"lda_{side}_ci"]), "ccs": (r[f"ccs_{side}"], r[f"ccs_{side}_ci"]),
                         "neural": (r[f"neural_{side}"], np.nan)}
                row[f"R_{side}_old"] = card.at[name, f"R_{side}"]
                if approved:
                    row[f"eer_{side}_old"] = card.at[name, f"eer_{side}"]
                    eers |= {"neural": 100 * card.at[name, f"adaptive_{side}_eer"],
                             "lda/ccs": 100 * card.at[name, f"lda_ccs_eer_{side}"]}
            else:
                c = combo[combo.condition == name]
                cand["neural"] = (100 * c[f"adaptive_{side}_top1"].mean(), hw(100 * c[f"adaptive_{side}_top1"]))
                eers["neural"] = 100 * c[f"adaptive_{side}_eer"].mean()
                for att, label in (("lda", "lda"), ("ccs2011_mcsvm", "ccs")):
                    v = lc[(lc.condition == name) & (lc.side == side) & (lc.attacker == att)]
                    cand[label] = (100 * v.top1.mean(), hw(100 * v.top1))
                    eers[label] = 100 * v.eer.mean()
            if (name, side) in best.index:
                b = best.loc[(name, side)]
                cand[f"strong:{b.attacker}"] = (b.top1, b.top1_hw)
            if (name, side) in best_eer.index:
                b = best_eer.loc[(name, side)]
                eers[f"strong:{b.attacker}"] = b.eer
            cand = {k: v for k, v in cand.items() if pd.notna(v[0])}
            arg = max(cand, key=lambda k: cand[k][0])
            row |= {f"R_{side}": cand[arg][0], f"R_{side}_hw": cand[arg][1], f"argmax_{side}": arg}
            if approved:
                eers = {k: v for k, v in eers.items() if pd.notna(v)}
                low = min(eers, key=eers.get)
                row |= {f"eer_{side}": eers[low], f"argmin_eer_{side}": low}
        if name in card.index:
            for m in ("path_dev", "shape_dev", "speed_r", "mk_rho", "kin_rho", "ci_overlap_all", "preserved", "dominated",
                      "target"):
                row[m if m not in ("dominated", "target") else f"{m}_old"] = card.at[name, m]
            if approved:
                row["kin_rho_old"] = card.at[name, "kin_rho"]
                row["kin_rho"] = kin.get((card.at[name, "method"], float(card.at[name, "strength"])), np.nan)
        else:
            f = fid.loc[name]
            row |= {"path_dev": f.path_dev_median, "shape_dev": f.shape_dev_median, "speed_r": f.speed_r_median,
                    "mk_rho": f[[f"mk_rho_{c}" for c in MK]].fillna(0.0).mean(),
                    "kin_rho": combo[combo.condition == name].kin_rho.mean()}
            if approved:
                row |= {"ci_overlap_all": l3.at[name, "ci_overlap_all"], "preserved": l3.at[name, "preserved"]}
        rows.append(row)
    out = pd.DataFrame(rows).set_index("condition")
    out["R_families"] = "max"
    out["dominated"] = dominated(out)
    raw = float(out.at["raw", "R_within"])
    out["target"] = 0
    for level, divisor in enumerate((2, 4, 8), start=1):
        out.loc[out.R_within <= raw / divisor, "target"] = level
    return out


def cmd_card(_args) -> None:
    """The 2026-11-30 review table (no D1/D6/D8) -> scorecard_review.csv, targets_review.csv."""
    out = build_card(approved=False)
    from scorecard import targets  # build_card put scripts/ on sys.path

    save(out.reset_index().round(3), "scorecard_review.csv")
    save(targets(out).round(2), "targets_review.csv")
    show = ["R_within_old", "R_within", "R_within_hw", "argmax_within", "R_cross", "path_dev", "shape_dev", "speed_r",
            "kin_rho", "dominated_old", "dominated", "target_old", "target"]
    print(out[show].round(2).to_string())
    print(targets(out).round(1).to_string(index=False))


def cmd_final(_args) -> None:
    """Scorecard with the decisions approved on 2026-12-01 (D1, D6, D8, D9; see build_card)
    -> scorecard_final_v2.csv, targets_final_v2.csv, strong_k4d8.csv (strong set on K = 4 + 8 Hz per attacker).
    v2 adds level 3 of the combinations (D9); the first version (scorecard_final.csv, targets_final.csv) had it empty
    and is otherwise identical. Existing files are not overwritten."""
    out = build_card(approved=True)
    from scorecard import targets  # build_card put scripts/ on sys.path

    tiers = targets(out)
    d8 = strong_table()
    d8 = d8[d8.condition == "k4_down8"]
    for frame, name in ((out.reset_index().round(3), "scorecard_final_v2.csv"), (tiers.round(2), "targets_final_v2.csv"),
                        (d8.round(2), "strong_k4d8.csv")):
        if (OUT / name).exists():
            print(f"{name} exists; not overwritten")
        else:
            save(frame, name)
    show = ["R_within_old", "R_within", "R_within_hw", "argmax_within", "R_cross", "R_cross_hw", "argmax_cross",
            "eer_within_old", "eer_within", "argmin_eer_within", "eer_cross_old", "eer_cross", "argmin_eer_cross",
            "kin_rho_old", "kin_rho", "dominated_old", "dominated", "target_old", "target"]
    print(out[[c for c in show if c in out]].round(2).to_string())
    print(tiers.round(1).to_string(index=False))
    print(d8[["attacker", "k", "side", "top1", "top1_hw", "eer", "seeds"]].round(1).to_string(index=False))


def cmd_final3(_args) -> None:
    """v2 plus downsampling at 7 and 6 Hz (run_guide_mid_rates_1201.md; approved rules only, no new measure)
    -> scorecard_final_v3.csv, targets_final_v3.csv, strong_mid.csv. v2 files stay as they are."""
    out = build_card(approved=True, mid=True)
    from scorecard import targets  # build_card put scripts/ on sys.path

    tiers = targets(out)
    strong = strong_table()
    strong = strong[strong.condition.isin(list(MID))]
    for frame, name in ((out.reset_index().round(3), "scorecard_final_v3.csv"), (tiers.round(2), "targets_final_v3.csv"),
                        (strong.round(2), "strong_mid.csv")):
        if (OUT / name).exists():
            print(f"{name} exists; not overwritten")
        else:
            save(frame, name)
    keep = ["down8", "down7", "down6", "down4", "k4_down8", "k2", "k2_down8"]
    show = ["R_within", "R_within_hw", "argmax_within", "R_cross", "argmax_cross", "eer_within", "eer_cross", "path_dev",
            "shape_dev", "speed_r", "mk_rho", "kin_rho", "ci_overlap_all", "preserved", "dominated", "target"]
    print(out.loc[[k for k in keep if k in out.index], show].round(3).to_string())
    print("dominated:", list(out.index[out.dominated]))
    print(tiers.round(2).to_string(index=False))


# ---------------------------------------------------------------- C2(b): timing decomposition
def cmd_timing(_args) -> None:
    """Strongest adaptive attacker as event-time information is added back to canonical positions (C2b)."""
    steps = [("k0", "K = 0: positions canonical, uniform 60 Hz clock (duration kept)"),
             ("canonical_events_pauses_inf", "+ event count (all intervals equal: duration and mean rate kept)"),
             ("events_pauses", "+ pauses > 50 ms kept (intervals inside runs equal)"),
             ("events_kept", "+ intervals inside runs (original event times)"),
             ("raw", "raw data")]
    table = strong_table()
    rows = []
    for cond, label in steps:
        for side in ("within", "cross"):
            for k in ("25", "all"):
                g = table[(table.condition == cond) & (table.side == side) & (table.k == k) & table.adaptive]
                b = g.loc[g.top1.idxmax()]
                row = {"condition": cond, "step": label, "side": side, "k": k, "max_adaptive_top1": b.top1,
                       "hw": b.top1_hw, "argmax": b.attacker}
                row |= {f"top1_{a}": v for a, v in g.set_index("attacker").top1.items()}
                rows.append(row)
    out = pd.DataFrame(rows)
    save(out.round(2), "timing_decomposition.csv")
    print(out[out.k == "25"].drop(columns="step").round(1).to_string(index=False))


# ---------------------------------------------------------------- C5 / C8: Bogazici
def paired(frame: pd.DataFrame, keys: list, col: str, a, b, value: str = "top1") -> pd.DataFrame:
    """Per-seed paired difference b - a of `value` (in points) between two levels of `col`."""
    wide = frame.pivot_table(index=keys + ["seed"], columns=col, values=value).reset_index()
    wide["diff"] = 100 * (wide[b] - wide[a])
    return wide.groupby(keys)["diff"].agg(diff="mean", diff_hw=hw).reset_index()


def cmd_bogazici(_args) -> None:
    files = [f for f in glob.glob(str(RES / "phase4" / "bogazici_review_enrolsize_seed*.csv")) if "smoke" not in f]
    e = pd.concat([pd.read_csv(f) for f in files])
    ps = e.groupby(["enrol_size", "attacker", "group", "seed"])[["top1", "top1_macro", "probes", "enrol_mean"]].mean().reset_index()
    out = ps.groupby(["enrol_size", "attacker", "group"]).agg(
        top1=("top1", "mean"), top1_hw=("top1", hw), top1_macro=("top1_macro", "mean"), probes=("probes", "mean"),
        enrol_mean=("enrol_mean", "mean"), seeds=("seed", "nunique")).reset_index()
    out[["top1", "top1_hw", "top1_macro"]] *= 100
    out = out.merge(paired(ps, ["attacker", "group"], "enrol_size", 400, 109), on=["attacker", "group"])
    orig = pd.concat([pd.read_csv(f) for f in glob.glob(str(RES / "phase4" / "bogazici_seed*.csv"))])
    orig = orig[orig.protocol == "enrol1"].groupby(["attacker", "group", "seed"]).top1.mean().groupby(["attacker", "group"]).mean()
    out["top1_bogazici_py"] = [100 * orig.get((a, g), np.nan) if s == 400 else np.nan
                               for s, a, g in zip(out.enrol_size, out.attacker, out.group, strict=True)]
    save(out.round(2), "bogazici_enrolsize.csv")
    print(out.round(1).to_string(index=False))

    files = [f for f in glob.glob(str(RES / "phase4" / "bogazici_review_commondays_summary_seed*.csv")) if "smoke" not in f]
    s = pd.concat([pd.read_csv(f) for f in files])
    keys = ["gap_from", "group", "attacker"]
    ps = s.groupby(keys + ["protocol", "seed"])[["top1", "top1_macro", "probes", "users", "top_user_share"]].mean().reset_index()
    out = ps.groupby(keys + ["protocol"]).agg(
        top1=("top1", "mean"), top1_hw=("top1", hw), top1_macro=("top1_macro", "mean"), top1_macro_hw=("top1_macro", hw),
        probes=("probes", "mean"), users=("users", "mean"), top_user_share=("top_user_share", "mean")).reset_index()
    out[["top1", "top1_hw", "top1_macro", "top1_macro_hw", "top_user_share"]] *= 100
    diff = paired(ps, keys, "protocol", "enrol1", "enrol3").merge(
        paired(ps, keys, "protocol", "enrol1", "enrol3", "top1_macro").rename(
            columns={"diff": "diff_macro", "diff_hw": "diff_macro_hw"}), on=keys)
    out = out.merge(diff, on=keys)
    save(out.round(2), "bogazici_commondays.csv")
    print(out[out.protocol == "enrol3"].drop(columns="protocol").round(1).to_string(index=False))


# ---------------------------------------------------------------- C7: SapiMouse
def cmd_sapimouse(_args) -> None:
    lda = pd.read_csv(RES / "phase2" / "privacy_free_lda_sapimouse.csv")
    neural = pd.concat([pd.read_csv(f).assign(seed=int(Path(f).stem.split("seed")[1]))
                        for f in glob.glob(str(RES / "phase2" / "privacy_free_sapimouse_seed*.csv"))])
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
        rows.append(row)
    out = pd.DataFrame(rows)
    save(out.round(2), "sapimouse_lda_vs_neural.csv")
    print(out.round(1).to_string(index=False))


# ---------------------------------------------------------------- C9: training data vs training length
def cmd_fx2(_args) -> None:
    a = pd.concat([pd.read_csv(f) for f in glob.glob(str(RES / "phase7" / "multi_seed*.csv"))]).assign(run="multi")
    b = pd.concat([pd.read_csv(f) for f in glob.glob(str(RES / "phase7" / "multi_fx2_seed*.csv")) if "smoke" not in f]).assign(run="fx2")
    frame = pd.concat([a, b])
    ps = frame.groupby(["run", "model", "dataset", "protocol", "seed"]).top1.mean().reset_index()
    out = ps.groupby(["run", "model", "dataset", "protocol"]).top1.agg(top1="mean", top1_hw=hw).reset_index()
    out[["top1", "top1_hw"]] *= 100
    save(out.round(2), "multi_fx2_summary.csv")
    print(out.round(1).to_string(index=False))
    # paired by split: epochs (findlater_x2 - findlater, same fx2 run), data (multi - findlater, same multi run),
    # epochs with all data (multi_x2 - multi, same multi run), data at 50 epochs (multi_x2 - findlater_x2, other runs)
    w = ps.assign(key=ps.run + ":" + ps.model).pivot_table(index=["dataset", "protocol", "seed"], columns="key", values="top1")
    contrasts = {"epochs, Findlater only (fx2 run)": ("fx2:findlater", "fx2:findlater_x2"),
                 "epochs, all data (multi run)": ("multi:multi", "multi:multi_x2"),
                 "data, 25 epochs (multi run)": ("multi:findlater", "multi:multi"),
                 "data, 50 epochs (multi_x2 vs fx2 run)": ("fx2:findlater_x2", "multi:multi_x2"),
                 "rerun check: Findlater 25 epochs (fx2 - multi run)": ("multi:findlater", "fx2:findlater")}
    rows = []
    for label, (lo, hi) in contrasts.items():
        d = 100 * (w[hi] - w[lo])
        for (ds, pr), v in d.groupby(["dataset", "protocol"]):
            rows.append({"contrast": label, "dataset": ds, "protocol": pr, "diff": v.mean(), "diff_hw": hw(v), "seeds": len(v)})
    diff = pd.DataFrame(rows)
    save(diff.round(2), "multi_fx2_contrasts.csv")
    print(diff.round(1).to_string(index=False))


# ---------------------------------------------------------------- C3 / C2(a): LDA feature groups and timing-only LDA
def cmd_lda(_args) -> None:
    rows = []
    for name in ("findlater", "bogazici"):
        path = OUT / f"lda_groups_{name}.csv"
        if not path.exists():
            print(f"missing {path.name}")
            continue
        g = pd.read_csv(path)
        g["side"] = g.protocol.str.replace("findlater-", "")
        keys = ["dataset", "condition", "features", "side", "group"] if name == "bogazici" else ["dataset", "condition", "features", "side"]
        ps = g.groupby(keys + ["seed"])[["top1", "eer"]].mean().reset_index()
        out = ps.groupby(keys).agg(top1=("top1", "mean"), top1_hw=("top1", hw), eer=("eer", "mean"),
                                   seeds=("seed", "nunique")).reset_index()
        rows.append(out)
    if rows:
        out = pd.concat(rows)
        out[["top1", "top1_hw", "eer"]] *= 100
        save(out.round(2), "lda_groups_summary.csv")
        for ds, part in out.groupby("dataset"):
            cols = ["condition", "side"] + (["group"] if ds == "bogazici" else [])
            print(ds)
            print(part.pivot_table(index="features", columns=cols, values="top1").round(1).to_string())
    path = OUT / "interval_attacker.csv"
    if path.exists():
        f = pd.read_csv(path)
        f["side"] = f.protocol.str.replace("findlater-", "")
        ps = f.groupby(["features", "side", "seed"])[["top1", "eer"]].mean().reset_index()
        out = ps.groupby(["features", "side"]).agg(top1=("top1", "mean"), top1_hw=("top1", hw), eer=("eer", "mean"),
                                                   seeds=("seed", "nunique")).reset_index()
        out[["top1", "top1_hw", "eer"]] *= 100
        save(out.round(2), "interval_attacker_summary.csv")
        print(out.round(1).to_string(index=False))
    else:
        print(f"missing {path.name}")


def cmd_pause(_args) -> None:
    """D5 (approved 2026-12-01): timing-only LDA with the pause threshold at 50 ms (main) and 100 ms (sensitivity),
    from interval_attacker.csv and interval_attacker_p100.csv (review_lda.py intervals [--pause-ms 100])."""
    parts = []
    for name in ("interval_attacker.csv", "interval_attacker_p100.csv"):
        f = pd.read_csv(OUT / name)
        f["side"] = f.protocol.str.replace("findlater-", "")
        ps = f.groupby(["threshold_ms", "features", "side", "seed"])[["top1", "eer"]].mean().reset_index()
        parts.append(ps.groupby(["threshold_ms", "features", "side"]).agg(
            top1=("top1", "mean"), top1_hw=("top1", hw), eer=("eer", "mean"), seeds=("seed", "nunique")).reset_index())
    out = pd.concat(parts)
    out[["top1", "top1_hw", "eer"]] *= 100
    save(out.round(2), "interval_threshold_sensitivity.csv")
    print(out.pivot_table(index="features", columns=["side", "threshold_ms"], values="top1").round(1).to_string())


COMMANDS = {"strong": cmd_strong, "eer": cmd_eer, "dfl": cmd_dfl, "kinrho": cmd_kinrho, "multcomp": cmd_multcomp,
            "card": cmd_card, "timing": cmd_timing, "bogazici": cmd_bogazici, "sapimouse": cmd_sapimouse, "fx2": cmd_fx2,
            "lda": cmd_lda, "final": cmd_final, "final3": cmd_final3, "pause": cmd_pause}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=list(COMMANDS))
    args = parser.parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
