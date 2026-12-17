"""Per-family linkage of downsampling at 7 and 6 Hz next to K = 4 + 8 Hz (2026-12-01, mid-rate runs).

Reads the same files as review_tables.build_card(mid=True) and lists every adaptive family on its own, so the
summary of the mid-rate runs can cite each family (R itself is the maximum over these, as in scorecard_final_v3.csv):
  neural      privacy_utility_seed*_{mid,p3}.csv, adaptive attacker, k = 25 (5 splits)
  lda, ccs    adaptive_lda_ccs_{mid,combo}.csv, k = 25 (5 splits, 3 repeats averaged within a split)
  strong:*    adaptive_strong_{mid,k4d8}_seed*.csv, adaptive families only, k = all and k = 25
Writes results/review/mid_rates_families.csv; refuses to overwrite it.

Usage: uv run python -I scripts/mid_rates_summary.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import review_tables as rt  # noqa: E402

CONDITIONS = {"down7": ("downsample", 7.0), "down6": ("downsample", 6.0), "k4_down8": ("combo", 1.0)}
OUT = rt.RES / "review" / "mid_rates_families.csv"


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT.name} exists; not overwriting")
    neural = rt.neural_per_seed(zero=True, tags=rt.PU_TAGS + ("mid",))
    lc = pd.concat([pd.read_csv(rt.RES / "phase2" / f"adaptive_lda_ccs_{t}.csv") for t in ("combo", "mid")])
    lc["side"] = lc.protocol.str.replace("findlater-", "")
    lc = lc.groupby(["condition", "side", "attacker", "seed"])[["top1", "eer"]].mean().reset_index()
    strong = rt.strong_table()
    strong = strong[strong.adaptive & strong.condition.isin(list(CONDITIONS))]

    rows = []
    for name, (method, strength) in CONDITIONS.items():
        c = neural[(neural.method == method) & (neural.strength.astype(float) == strength)]
        for side in ("within", "cross"):
            top, eer = 100 * c[f"adaptive_{side}_top1"], 100 * c[f"adaptive_{side}_eer"]
            rows.append({"condition": name, "side": side, "family": "neural", "k": "25", "top1": top.mean(),
                         "top1_hw": rt.hw(top), "eer": eer.mean(), "eer_hw": rt.hw(eer), "seeds": len(c)})
            for attacker, label in (("lda", "lda"), ("ccs2011_mcsvm", "ccs")):
                v = lc[(lc.condition == name) & (lc.side == side) & (lc.attacker == attacker)]
                rows.append({"condition": name, "side": side, "family": label, "k": "25", "top1": 100 * v.top1.mean(),
                             "top1_hw": rt.hw(100 * v.top1), "eer": 100 * v.eer.mean(), "eer_hw": rt.hw(100 * v.eer),
                             "seeds": v.seed.nunique()})
            for _, s in strong[strong.side == side].query("condition == @name").iterrows():
                rows.append({"condition": name, "side": side, "family": f"strong:{s.attacker}", "k": s.k,
                             "top1": s.top1, "top1_hw": s.top1_hw, "eer": s.eer, "eer_hw": s.eer_hw, "seeds": s.seeds})
    table = pd.DataFrame(rows).round(2)
    table.to_csv(OUT, index=False)
    print(f"-> {OUT.relative_to(rt.ROOT)}")
    view = table[(table.k == "all") | table.family.isin(["neural", "lda", "ccs"])]
    print(view.pivot_table(index=["condition", "side"], columns="family", values="top1", sort=False).round(1).to_string())


if __name__ == "__main__":
    main()
