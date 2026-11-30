"""Maximum over all four attacker families per defense (Findlater, 166 held-out users, 5 splits, Top-1 %).

  LDA, CCS 2011 (multiclass)  results/phase2/adaptive_lda_ccs.csv (this summary computes mean ± 95% CI)
  Neural (adaptive, k = 25)   5-split means from PHASE2_REPORT.md (privacy_utility_seed*_{full,p3,dst}.csv)
  Strong set (neural, neural x2, SapiMouse FCN; k = 25 or all probe movements)
                              5-split maxima from PHASE2_REPORT.md (adaptive_strong_seed*.csv);
                              only run for raw, K = 1, K = 0, 4 Hz and event times kept

Output: results/phase2/attacker_max.csv

Usage: uv run python -I scripts/summarize_attacker_max.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
P2 = ROOT / "results" / "phase2"
ORDER = ["raw", "gauss16", "jitter40", "smooth400", "uniform_clock", "blend075", "events_kept", "down8", "down4",
         "down2", "down1", "k4", "k2", "k1", "k0"]
# Adaptive neural encoder, k = 25, mean of 5 splits: (within, cross).
NEURAL = {"raw": (82.5, 38.8), "gauss16": (53.7, 15.3), "jitter40": (65.6, 19.3), "smooth400": (71.3, 21.0),
          "uniform_clock": (82.5, 39.1), "blend075": (78.0, 27.7), "events_kept": (59.2, 11.7),
          "down8": (46.2, 7.9), "down4": (28.8, 4.3), "down2": (16.5, 2.7), "down1": (9.0, 1.8),
          "k4": (44.1, 6.4), "k2": (31.2, 4.1), "k1": (20.2, 2.3), "k0": (5.0, 1.1)}
# Strong set maximum (neural, neural x2, FCN; k = 25 or all probe movements).
STRONG = {"raw": (83.0, 51.1), "k1": (21.4, 2.8), "k0": (5.6, 1.6), "down4": (30.5, 4.9), "events_kept": (72.1, 26.1)}
PROTOCOL = {"findlater-within": "within", "findlater-cross": "cross"}


def ci(values: np.ndarray) -> tuple[float, float]:
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan
    return float(values.mean()), float(half)


def main() -> None:
    lc = pd.read_csv(P2 / "adaptive_lda_ccs.csv")
    lc = lc[lc.attacker.isin(["lda", "ccs2011_mcsvm"])].assign(protocol=lambda f: f.protocol.map(PROTOCOL))
    per_seed = lc.groupby(["condition", "attacker", "protocol", "seed"]).top1.mean().mul(100).reset_index()
    rows = []
    for cond in ORDER:
        row = {"condition": cond}
        for p, j in (("within", 0), ("cross", 1)):
            for attacker, tag in (("lda", "lda"), ("ccs2011_mcsvm", "ccs")):
                v = per_seed[(per_seed.condition == cond) & (per_seed.attacker == attacker) & (per_seed.protocol == p)].top1
                row[f"{tag}_{p}"], row[f"{tag}_{p}_ci"] = ci(v.to_numpy())
                row[f"{tag}_{p}_n"] = len(v)
            row[f"neural_{p}"] = NEURAL[cond][j]
            row[f"strong_{p}"] = STRONG.get(cond, (np.nan, np.nan))[j]
            candidates = {"LDA": row[f"lda_{p}"], "CCS": row[f"ccs_{p}"], "neural": row[f"neural_{p}"],
                          "strong": row[f"strong_{p}"]}
            best = max((v, k) for k, v in candidates.items() if not np.isnan(v))
            row[f"max_{p}"], row[f"argmax_{p}"] = best
            prev = max(v for v in (row[f"neural_{p}"], row[f"strong_{p}"]) if not np.isnan(v))
            row[f"prev_max_{p}"] = prev
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(P2 / "attacker_max.csv", index=False)
    show = out[["condition", "lda_within", "lda_within_ci", "ccs_within", "neural_within", "strong_within", "prev_max_within",
                "max_within", "argmax_within", "lda_cross", "lda_cross_ci", "ccs_cross", "neural_cross", "strong_cross",
                "prev_max_cross", "max_cross", "argmax_cross", "lda_within_n"]]
    print(show.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
