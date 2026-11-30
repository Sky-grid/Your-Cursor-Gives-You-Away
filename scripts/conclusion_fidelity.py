"""Preservation level 3 of every defense: do the accessibility study's conclusions survive?

Reruns U1 of accessibility_utility.py on each released dataset (per task and measure, per-user means
regressed on motor impairment and age; standardized coefficients, 414 users) and compares every
coefficient with the raw-data one:

  ci_overlap   interval overlap of the 95% confidence intervals (Karr et al. 2006), in the form of
               Snoke et al. (2018, eq. 7): IO = 0.5 [I / (u_o - l_o) + I / (u_s - l_s)],
               I = min(u_o, u_s) - max(l_o, l_s); 1 = identical intervals, < 0 = disjoint intervals
  std_diff     |b_s - b_o| / se_o, the standardized difference of Snoke et al. (2018)
  preserved / lost / reversed / preserved_large
               shares of the raw-significant effects (p < .05), as in PHASE5_REPORT.md

Both interval measures are summarized by their median over all 66 coefficients and over the 43
raw-significant ones. Released features are cached per condition (cache/findlater/kin_*.parquet).

Usage: uv run python -I scripts/conclusion_fidelity.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from accessibility_utility import FEATS, condition_features, participants, study_effects  # noqa: E402
from privacy_utility import windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase8"
CONDITIONS = {  # scorecard name (as in attacker_max.csv) -> (method, strength)
    "raw": ("none", 0.0), "gauss16": ("gauss", 16.0), "jitter40": ("jitter", 40.0),
    "smooth400": ("smooth", 400.0), "uniform_clock": ("uniform_clock", 60.0), "blend075": ("canonical", 0.75),
    "events_kept": ("canonical_events", 1.0), "down8": ("downsample", 8.0), "down4": ("downsample", 4.0),
    "down2": ("downsample_low", 2.0), "down1": ("downsample_low", 1.0), "k4": ("canonical_dst", 4.0),
    "k2": ("canonical_dst", 2.0), "k1": ("canonical_dst", 1.0), "k0": ("canonical", 1.0),
}
KEY = ["task", "measure", "predictor"]


def interval(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    half = stats.t.ppf(0.975, frame.n - 3) * frame.se  # intercept, MI and age
    return frame.beta - half, frame.beta + half


def main() -> None:
    raw, meta = windows()
    meta = meta.reset_index(drop=True)
    meta["user"] = meta["user"].astype(str)
    people = participants()
    OUT.mkdir(parents=True, exist_ok=True)
    effects = []
    for name, (method, strength) in CONDITIONS.items():
        kin = condition_features(raw, meta, method, strength).dropna(subset=FEATS)
        effects += [r | {"condition": name} for r in study_effects(kin, people)]
        print(f"  {name}: {len(kin)} trials", flush=True)
    effects = pd.DataFrame(effects)
    effects.to_csv(OUT / "conclusion_effects.csv", index=False)

    base = effects[effects.condition == "raw"].set_index(KEY)
    lo_o, hi_o = interval(base)
    sig = base.p < 0.05
    large = sig & (base.beta.abs() >= 0.3)
    rows = []
    for name, part in effects.groupby("condition", sort=False):
        part = part.set_index(KEY).loc[base.index]
        lo_s, hi_s = interval(part)
        inter = np.minimum(hi_o, hi_s) - np.maximum(lo_o, lo_s)
        io = 0.5 * (inter / (hi_o - lo_o) + inter / (hi_s - lo_s))
        diff = (part.beta - base.beta).abs() / base.se
        p = part.p.fillna(1.0)  # constant measure (e.g. one submovement): effect lost
        same = np.sign(part.beta) == np.sign(base.beta)
        kept = (p < 0.05) & same
        rows.append({"condition": name, "ci_overlap_all": float(io.median()), "ci_overlap_sig": float(io[sig].median()),
                     "std_diff_all": float(diff.median()), "std_diff_sig": float(diff[sig].median()),
                     "disjoint_sig": float((inter[sig] < 0).mean()), "raw_sig": int(sig.sum()),
                     "preserved": float(kept[sig].mean()), "lost": float((p[sig] >= 0.05).mean()),
                     "reversed": float(((p < 0.05) & ~same)[sig].mean()),
                     "preserved_large": float(kept[large].mean()), "n_large": int(large.sum())})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "conclusions.csv", index=False)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
