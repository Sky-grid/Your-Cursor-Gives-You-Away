"""Checks without new runs (DESKTOP_TODO_1209 C1-C3, 2026-12-09). Reads result CSVs only; prints aggregate numbers only.

C1  K = 4 + 8 Hz (combo:1) on Buffalo and Bogazici: which attacker families were run on which splits, for each risk
    column of the long-term scorecard (buffalo_k4d8 / bogazici_k4d8 for neural, FCN, LDA; *_ccs for CCS).
C2  Bogazici (and Buffalo, for comparison): rows whose R changed when CCS was added (3 families -> 4), from
    results/phase10/scorecard_longterm_ccs_<dataset>.csv.
C3  Buffalo gallery size per protocol: the `users` column of every Buffalo result file (one value per protocol).
Usage: uv run python -I -W ignore scripts/phase10_c_checks.py
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from scorecard_longterm import SETUP  # noqa: E402

P7, P10 = ROOT / "results" / "phase7", ROOT / "results" / "phase10"
SEEDS = range(1, 6)


def c1() -> None:
    print("== C1: K = 4 + 8 Hz (combo:1), families x splits per risk column")
    for dataset, (_files, cols, main_col) in SETUP.items():
        f = pd.concat([pd.read_csv(P7 / f"{dataset}_{t}_seed{s}.csv") for t in ("k4d8", "ccs") for s in SEEDS])
        f = f[(f.method == "combo") & (f.strength == 1.0)]
        for col, (prot, grp) in cols.items():
            part = f[(f.protocol == prot) & (f.group == grp)]
            seeds = part.groupby("attacker").seed.apply(lambda s: ",".join(map(str, sorted(s.unique()))))
            top1 = part.groupby(["attacker", "seed"]).top1.mean().groupby("attacker").mean().mul(100)
            fams = {"neural", "fcn", "lda", "ccs2011_mcsvm"}
            ok = fams <= set(seeds.index) and all(seeds[a] == "1,2,3,4,5" for a in fams)
            print(f"{dataset} {col}{' (main)' if col == main_col else ''}: all four on splits 1-5: {ok}")
            for a in seeds.index:
                print(f"   {a:14s} splits {seeds[a]}  mean Top-1 {top1[a]:.2f}%")


def c2() -> None:
    print("\n== C2: R with 3 families vs 4 (CCS added); rows that differ")
    for dataset, (_files, cols, _main) in SETUP.items():
        card = pd.read_csv(P10 / f"scorecard_longterm_ccs_{dataset}.csv").set_index("condition")
        for col in cols:
            d = (card[col] - card[f"{col}_3fam"]).abs()
            u = (card[f"{col}_upper"] - card[f"{col}_3fam_upper"]).abs()
            lv = card[f"{col}_level_upper"].fillna("").astype(str) != card[f"{col}_3fam_level_upper"].fillna("").astype(str)
            moved = card[(d > 1e-9) | (u > 1e-9) | lv]
            print(f"{dataset} {col}: {len(moved)} of {len(card)} rows changed (max |dR| {d.max():.2e})")
            for c, r in moved.iterrows():
                print(f"   {c}: R {r[f'{col}_3fam']:.4f} -> {r[col]:.4f}, upper {r[f'{col}_3fam_upper']:.4f} -> "
                      f"{r[f'{col}_upper']:.4f}, level {r[f'{col}_3fam_level_upper']} -> {r[f'{col}_level_upper']}")
        if dataset == "buffalo":
            for c in ("raw", "k4_down8"):
                print(f"   {c}: R_4w upper {card.at[c, 'R_4w_upper']:.2f} (3 families {card.at[c, 'R_4w_3fam_upper']:.2f})")


def c3() -> None:
    print("\n== C3: Buffalo gallery size (`users`) per protocol, over all Buffalo result files")
    need = ["protocol", "group", "users", "chance"]
    files = [f for f in glob.glob(str(P7 / "buffalo_*seed*.csv"))
             if "smoke" not in f and set(need) <= set(pd.read_csv(f, nrows=0).columns)]
    f = pd.concat([pd.read_csv(x, usecols=need) for x in files])
    g = f.groupby(["protocol", "group"]).agg(users=("users", lambda s: sorted(s.unique())),
                                             chance=("chance", lambda s: sorted(s.round(6).unique())),
                                             rows=("users", "size"))
    print(f"{len(files)} files")
    print(g.to_string())


if __name__ == "__main__":
    c1()
    c2()
    c3()
