"""Defense scorecards for the long-term datasets (Buffalo, Bogazici), with the approved framework (PHASE8_REPORT.md).

Protection: residual risk R = Top-1 (%) of the strongest of the neural, FCN and LDA attackers, all re-fitted on released
data (maximum per split, then mean over five splits), and the lowest EER. Protocols:
  Buffalo   enrol session 1; probe session 2 (about 4 weeks; main) and session 3 (about 8 weeks)
  Bogazici  enrol the first day; probe 1-3 days later and more than 14 days later (main)
Preservation: L1 and kin_rho from fidelity_multi.py (L2 MacKenzie measures and L3 cannot be computed here).
Decision: dominance on the main R and the three L1 measures (as scorecard.py); risk targets at 1/2, 1/4, 1/8 of the
raw-data main R, with the preservation measures on which each qualifying defense is best.
Inputs: results/phase7/buffalo_{raw,defenses,defenses2}_seed*.csv, results/phase4/bogazici_seed*.csv (raw),
results/phase7/bogazici_{defenses,defenses2}_seed*.csv, results/phase9/fidelity_multi.csv.
Output: results/phase9/scorecard_<dataset>.csv, targets_<dataset>.csv

Usage: uv run python -I scripts/scorecard_longterm.py
"""

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P4, P7, OUT = ROOT / "results" / "phase4", ROOT / "results" / "phase7", ROOT / "results" / "phase9"
NAMES = {("none", 0.0): "raw", ("gauss", 16.0): "gauss16", ("jitter", 40.0): "jitter40", ("smooth", 400.0): "smooth400",
         ("uniform_clock", 60.0): "uniform_clock", ("canonical_events", 1.0): "events_kept",
         ("downsample", 8.0): "down8", ("downsample", 4.0): "down4", ("downsample_low", 2.0): "down2",
         ("downsample_low", 1.0): "down1", ("canonical_dst", 2.0): "k2", ("canonical_dst", 1.0): "k1",
         ("canonical", 1.0): "k0"}
SETUP = {  # dataset -> (files, {column: (protocol, group)}, main column)
    "buffalo": ([P7 / "buffalo_raw_seed*.csv", P7 / "buffalo_defenses_seed*.csv", P7 / "buffalo_defenses2_seed*.csv"],
                {"R_4w": ("s1->s2", "all"), "R_8w": ("s1->s3", "all")}, "R_4w"),
    "bogazici": ([P4 / "bogazici_seed*.csv", P7 / "bogazici_defenses_seed*.csv", P7 / "bogazici_defenses2_seed*.csv"],
                 {"R_1to3d": ("enrol1", "1-3 days"), "R_over14d": ("enrol1", ">14 days")}, "R_over14d"),
}
PRESERVATION = {"path_dev": False, "shape_dev": False, "speed_r": True, "kin_rho": True}  # higher is better?


def load(patterns: list[Path]) -> pd.DataFrame:
    frames = []
    for pattern in patterns:
        for f in glob.glob(str(pattern)):
            frame = pd.read_csv(f)
            if "method" not in frame:  # the raw Bogazici run (phase 4) has no defense columns
                frame = frame.assign(method="none", strength=0.0)
            frames.append(frame)
    frame = pd.concat(frames)
    frame["condition"] = [NAMES.get((m, float(s))) for m, s in zip(frame.method, frame.strength, strict=True)]
    return frame[frame.condition.notna()]


def protection(frame: pd.DataFrame, columns: dict) -> pd.DataFrame:
    out = {}
    for col, (protocol, group) in columns.items():
        part = frame[(frame.protocol == protocol) & (frame.group == group)]
        split = part.groupby(["condition", "attacker", "seed"])[["top1", "eer"]].mean()
        out[col] = split.top1.groupby(["condition", "seed"]).max().groupby("condition").mean() * 100
        out[col.replace("R_", "eer_")] = split.eer.groupby(["condition", "attacker"]).mean().groupby("condition").min() * 100
        out[col.replace("R_", "seeds_")] = part.groupby("condition").seed.nunique()
    return pd.DataFrame(out)


def dominated(card: pd.DataFrame, risk: str) -> pd.Series:
    out = pd.Series(False, index=card.index)
    for a in card.index:
        for b in card.index:
            if b != a and (card.at[b, risk] < card.at[a, risk] and card.at[b, "path_dev"] <= card.at[a, "path_dev"]
                           and card.at[b, "shape_dev"] <= card.at[a, "shape_dev"]
                           and card.at[b, "speed_r"] >= card.at[a, "speed_r"]):
                out[a] = True
                break
    return out


def targets(card: pd.DataFrame, risk: str) -> pd.DataFrame:
    raw, rows = float(card.at["raw", risk]), []
    for level, divisor in enumerate((2, 4, 8), start=1):
        part = card[card[risk] <= raw / divisor].dropna(subset=list(PRESERVATION))
        if part.empty:
            rows.append({"target": level, "threshold": raw / divisor, "condition": "(none)"})
            continue
        best = {m: part[m].idxmax() if higher else part[m].idxmin() for m, higher in PRESERVATION.items()}
        for name in part.index:
            wins = [m for m in PRESERVATION if best[m] == name]
            rows.append({"target": level, "threshold": raw / divisor, "condition": name, risk: part.at[name, risk],
                         "best_on": len(wins), "best_measures": " ".join(wins)})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fid_path = OUT / "fidelity_multi.csv"
    fid = pd.read_csv(fid_path) if fid_path.exists() else None
    for dataset, (patterns, columns, main_col) in SETUP.items():
        card = protection(load(patterns), columns)
        if fid is not None and (fid.dataset == dataset).any():
            part = fid[fid.dataset == dataset].set_index("condition")
            card = card.join(part[["path_dev_median", "shape_dev_median", "speed_r_median", "kin_rho"]].rename(
                columns=lambda c: c.replace("_median", "")))
        if {"path_dev", "shape_dev", "speed_r"} <= set(card.columns):
            scored = card.dropna(subset=[main_col, "path_dev"])
            card["dominated"] = dominated(scored, main_col).reindex(card.index, fill_value=False)
            tiers = targets(scored, main_col)
            tiers.to_csv(OUT / f"targets_{dataset}.csv", index=False)
        else:
            tiers = None
        order = [n for n in NAMES.values() if n in card.index]
        card = card.loc[order]
        card.to_csv(OUT / f"scorecard_{dataset}.csv")
        print(f"== {dataset} (main risk: {main_col})")
        print(card.round(3).to_string())
        if tiers is not None:
            print(tiers.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
