"""Summaries of the overnight runs (results/phase7, plus the *_attr outputs of phases 2 and 5).

Prints mean +- 95% t-interval half-width over seeds (Top-1 in %). Missing inputs are skipped.

Usage: uv run python -I scripts/summarize_phase7.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
P7 = ROOT / "results" / "phase7"


def ci(values: pd.Series) -> str:
    values = values.dropna()
    if len(values) < 2:
        return f"{values.mean():.1f} (n={len(values)})"
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return f"{values.mean():.1f} ± {half:.1f}"


def per_seed(frame: pd.DataFrame, keys: list[str], col: str = "top1", scale: float = 100) -> pd.DataFrame:
    seed_means = frame.groupby([*keys, "seed"])[col].mean().reset_index()
    seed_means[col] *= scale
    return seed_means.groupby(keys)[col].apply(ci)


def load(pattern: str, base: Path = P7) -> pd.DataFrame | None:
    files = sorted(base.glob(pattern))
    return pd.concat([pd.read_csv(f) for f in files]) if files else None


def section(title: str) -> None:
    print(f"\n{'=' * 8} {title}")


def main() -> None:
    raw = load("buffalo_raw_seed*.csv")
    if raw is not None:
        section(f"J1 Buffalo raw linkage (seeds {sorted(raw.seed.unique())}; chance {100 / 148:.2f}%)")
        print(per_seed(raw, ["group", "attacker", "protocol"]).unstack("protocol").to_string())
        print(per_seed(raw[raw.group == "all"], ["attacker", "protocol"], "top5").unstack("protocol").to_string())
        print("EER", per_seed(raw[raw.group == "all"], ["attacker", "protocol"], "eer").unstack("protocol").to_string())
    multi = load("multi_seed*.csv")
    if multi is not None:
        section(f"J3 multi-dataset attacker (seeds {sorted(multi.seed.unique())})")
        view = multi[~multi.group.isin(["same", "switched"])]
        print(per_seed(view, ["dataset", "protocol", "model"]).unstack("model").to_string())
    defenses = load("buffalo_defenses_seed*.csv")
    if defenses is not None and raw is not None:
        section(f"J2 Buffalo defenses, adaptive attackers (seeds {sorted(defenses.seed.unique())})")
        both = pd.concat([raw, defenses])
        both = both[both.group == "all"]
        print(per_seed(both, ["method", "strength", "attacker", "protocol"]).unstack("protocol").to_string())
        seed_max = (both.groupby(["method", "strength", "protocol", "attacker", "seed"]).top1.mean()
                    .groupby(["method", "strength", "protocol", "seed"]).max().reset_index())
        seed_max["top1"] *= 100
        print("max over attackers")
        print(seed_max.groupby(["method", "strength", "protocol"]).top1.apply(ci).unstack("protocol").to_string())
    scaling = load("buffalo_scaling_seed*.csv")
    if scaling is not None:
        section(f"J4 Buffalo linkage vs gallery size N and probe size k (seeds {sorted(scaling.seed.unique())})")
        print(per_seed(scaling[scaling.k == 25], ["protocol", "attacker", "n"]).unstack("n").to_string())
        print(per_seed(scaling[(scaling.attacker == "neural") & (scaling.n == 148)], ["protocol", "k"]).unstack("k")
              .to_string())
        chance = scaling[scaling.k == 25].groupby("n").chance.mean().mul(100).round(2)
        print("chance by N:", chance.to_dict())
    attr = load("privacy_utility_seed*_attr.csv", ROOT / "results" / "phase2")
    if attr is not None:
        section("J5a attribute defenses: adaptive neural re-identification and utility (Findlater)")
        attr["seed"] = attr.groupby(["method", "strength"]).cumcount() + 1
        cols = ["adaptive_within_top1", "adaptive_cross_top1", "mt_err_ms", "tp_rel_err", "kin_rho_peak_speed",
                "task_acc"]
        print(attr.groupby(["method", "strength"])[cols].mean().round(3).to_string())
    detect = load("detection_attr.csv", ROOT / "results" / "phase5")
    if detect is not None:
        section("J5b motor-impairment AUC and age rho (adaptive, all features / movement time only)")
        view = detect.groupby(["features", "mode", "method", "strength"], sort=False)[["mi_auc", "age_rho"]].mean()
        print(view.round(3).to_string())
        summary = ROOT / "results" / "phase5" / "study_summary_attr.csv"
        if summary.exists():
            print(pd.read_csv(summary).round(3).to_string())
    lda = ROOT / "results" / "phase2" / "adaptive_lda_ccs_attr.csv"
    if lda.exists():
        section("J5c adaptive LDA / CCS on attribute defenses")
        frame = pd.read_csv(lda)
        print(per_seed(frame, ["condition", "attacker", "protocol"]).unstack("protocol").to_string())
    bog = load("bogazici_defenses_seed*.csv")
    if bog is not None:
        section(f"J6 Bogazici defenses, adaptive attackers (seeds {sorted(bog.seed.unique())})")
        print(per_seed(bog[bog.protocol == "enrol1"], ["method", "strength", "attacker", "group"]).unstack("group")
              .to_string())


if __name__ == "__main__":
    main()
