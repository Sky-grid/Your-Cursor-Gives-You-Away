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
Means over seeds with 95% t half-widths. Static attackers are reported but never enter an "adaptive" maximum.

Usage: uv run python -I -W ignore scripts/review_tables.py strong|eer|dfl|kinrho|multcomp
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
NAMES = {("none", 0.0): "raw", ("canonical_dst", 1.0): "k1", ("canonical", 1.0): "k0", ("downsample", 4.0): "down4",
         ("canonical_events", 1.0): "events_kept", ("canonical_dst", 2.0): "k2", ("downsample_low", 2.0): "down2",
         ("canonical_events_pauses", 50.0): "events_pauses"}


def hw(v: pd.Series) -> float:
    v = v.dropna()
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


def save(frame: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / name, index=False)
    print(f"-> results/review/{name}")


# ---------------------------------------------------------------- A4 / A5
def strong_table(pattern: str = "adaptive_strong*_seed*.csv") -> pd.DataFrame:
    files = [f for f in glob.glob(str(RES / "phase2" / pattern)) if "smoke" not in f]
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
    table = strong_table()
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
    strong = strong_table()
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


COMMANDS = {"strong": cmd_strong, "eer": cmd_eer, "dfl": cmd_dfl, "kinrho": cmd_kinrho, "multcomp": cmd_multcomp}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=list(COMMANDS))
    args = parser.parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
