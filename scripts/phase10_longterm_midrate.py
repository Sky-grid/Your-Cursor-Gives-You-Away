"""Long-term scorecards with downsampling at 6 and 7 Hz (DESKTOP_TODO_1209 D, 2026-12-09).

Rows: every row of results/phase10/scorecard_longterm_ccs_<dataset>.csv (copied unchanged) plus down6 and down7 from
results/phase7/<dataset>_midrate_seed{1..5}.csv (neural, FCN, LDA, CCS in one run; scripts/run_phase10_midrate.sh).
The new rows get the same columns by the same rule as phase10_longterm_ccs.py: per risk column and split, R4 = maximum
over the four families (R3 = neural, FCN, LDA); mean over splits 1-5, 95% t half-width, upper limit, per-split argmax,
F4 and the absolute level of the upper limit (33 / 20 / 9 %, Mac rule 2026-12-06, only when F4 holds).
L1 and kin_rho of the new rows: results/phase10/midrate_fidelity_multi.csv (tol_fidelity_multi.py, released as in
fidelity_multi.py, split 0). Check: its raw and k0 rows equal the L1/kin_rho of raw and k0 in the base scorecard.
Check: down6 split 1 LDA and CCS equal the self-test run (midrateselftest, deterministic families).
Dominance on all rows of each file, as scorecard_longterm.dominated (main risk column; lower R and at least as good on
path_dev, shape_dev, speed_r), with the dominating rows (dominated_by). The 17 base rows are scored the same way
without the new rows, to show which verdicts the new rows change (columns dominated_base, dominated_by_base).
Outputs (refuse to overwrite): results/phase10/scorecard_longterm_midrate_<dataset>.csv
Usage: uv run python -I -W ignore scripts/phase10_longterm_midrate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase10_longterm_ccs import CCS, FAM3, SEEDS, hw, level  # noqa: E402
from scorecard_longterm import SETUP, dominated  # noqa: E402

P7, P10 = ROOT / "results" / "phase7", ROOT / "results" / "phase10"
MID = {6.0: "down6", 7.0: "down7"}
L1 = ["path_dev", "shape_dev", "speed_r", "kin_rho"]


def dominators(card: pd.DataFrame, risk: str) -> list[str]:
    return [" ".join(b for b in card.index if b != a and card.at[b, risk] < card.at[a, risk]
                     and card.at[b, "path_dev"] <= card.at[a, "path_dev"]
                     and card.at[b, "shape_dev"] <= card.at[a, "shape_dev"]
                     and card.at[b, "speed_r"] >= card.at[a, "speed_r"]) for a in card.index]


def main() -> None:
    outs = {d: P10 / f"scorecard_longterm_midrate_{d}.csv" for d in SETUP}
    for path in outs.values():
        if path.exists():
            raise SystemExit(f"{path.name} exists; not overwriting")
    fid = pd.read_csv(P10 / "midrate_fidelity_multi.csv").rename(columns=lambda c: c.replace("_median", ""))
    for dataset, (_patterns, columns, main_col) in SETUP.items():
        base = pd.read_csv(P10 / f"scorecard_longterm_ccs_{dataset}.csv", index_col=0)
        f = fid[fid.dataset == dataset].set_index("condition")
        gap = max((f.loc[c, L1] - base.loc[c, L1]).abs().max() for c in ("raw", "k0"))
        print(f"check {dataset}: raw/k0 L1 and kin_rho vs base scorecard, max |diff| {gap:.2e}", flush=True)
        if not gap < 1e-9:
            raise SystemExit(f"{dataset}: preservation file does not match the base scorecard; stopping")

        run = pd.concat([pd.read_csv(P7 / f"{dataset}_midrate_seed{s}.csv") for s in SEEDS], ignore_index=True)
        if set(zip(run.method, run.strength)) != {("downsample", 6.0), ("downsample", 7.0)}:
            raise SystemExit(f"{dataset}: unexpected conditions in the midrate run")
        run["condition"] = run.strength.map(MID)
        st = pd.read_csv(P7 / f"{dataset}_midrateselftest_seed1.csv")
        st = st[(st.method == "downsample") & (st.strength == 6.0) & st.attacker.isin(["lda", CCS])]
        m = st.merge(run[(run.seed == 1) & (run.strength == 6.0)], on=["protocol", "group", "attacker", "repeat"])
        sgap = (m.top1_x - m.top1_y).abs().max()
        print(f"check {dataset}: down6 split 1 LDA/CCS vs self-test, {len(m)} rows, max |diff| {sgap:.2e}", flush=True)
        if not (len(m) == len(st) and sgap < 1e-12):
            raise SystemExit(f"{dataset}: LDA/CCS do not reproduce the self-test; stopping")

        new = pd.DataFrame(index=list(MID.values()))
        for col, (protocol, group) in columns.items():
            part = run[(run.protocol == protocol) & (run.group == group)]
            per = part.groupby(["condition", "attacker", "seed"]).top1.mean().mul(100).unstack("attacker")
            fams = [*FAM3, CCS]
            for cond in new.index:
                p = per.loc[cond]
                ok = p[fams].notna().all(axis=None) and len(p) == len(SEEDS)
                v, v3 = p[fams].max(axis=1), p[FAM3].max(axis=1).to_numpy()
                new.loc[cond, f"{col}_3fam"] = v3.mean()
                new.loc[cond, f"{col}_3fam_upper"] = v3.mean() + hw(v3)
                new.loc[cond, f"{col}_3fam_level_upper"] = level(v3.mean() + hw(v3), True)
                new.loc[cond, f"{col}_ccs"] = p[CCS].mean()
                new.loc[cond, col] = v.mean()
                new.loc[cond, f"{col}_hw"] = hw(v.to_numpy())
                new.loc[cond, f"{col}_upper"] = v.mean() + hw(v.to_numpy())
                new.loc[cond, f"{col}_split_argmax"] = " ".join(p[fams].idxmax(axis=1))
                new.loc[cond, f"{col}_ccs_max_splits"] = int((p[fams].idxmax(axis=1) == CCS).sum())
                new.loc[cond, f"{col}_f4"] = bool(ok)
                new.loc[cond, f"{col}_level_upper"] = level(v.mean() + hw(v.to_numpy()), bool(ok))
                for s, x in v.items():
                    new.loc[cond, f"{col}_split{s}"] = x
        new = new.join(f[L1])
        card = pd.concat([base, new[base.columns]])
        card["dominated_base"] = dominated(base, main_col).reindex(card.index)
        card["dominated_by_base"] = pd.Series(dominators(base, main_col), index=base.index).reindex(card.index)
        card["dominated"] = dominated(card, main_col)
        card["dominated_by"] = dominators(card, main_col)
        card.index.name = "condition"
        card.to_csv(outs[dataset])

        show = [main_col, f"{main_col}_hw", f"{main_col}_upper", f"{main_col}_level_upper", f"{main_col}_split_argmax",
                *L1, "dominated_base", "dominated"]
        print(f"== {dataset} (main risk {main_col})\n{card[show].round(3).to_string()}", flush=True)
        changed = [c for c in base.index if bool(card.at[c, "dominated"]) != bool(card.at[c, "dominated_base"])]
        print(f"verdicts of base rows changed by the new rows: {changed or 'none'}", flush=True)
        for c in [*changed, *new.index]:
            print(f"   {c}: dominated by [{card.at[c, 'dominated_by']}]", flush=True)
    print(f"-> {', '.join(str(p.relative_to(ROOT)) for p in outs.values())}")


if __name__ == "__main__":
    main()
