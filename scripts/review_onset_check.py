"""Review check (C3, results/review/SUMMARY.md B4): after K = 0, do the "shape" features depend on the pixel amplitude?

trial_features (features.py) starts a movement at the first sample more than ONSET_PX = 2 px from its start. On the
straight minimum-jerk path of the K = 0 release, the share of the movement cut by that rule depends on the amplitude
in pixels, so t_peak, the speed profile and the acceleration features change with the amplitude even at a fixed
duration. Synthetic straight movements only; no data are read.

Usage: uv run python -I -W ignore scripts/review_onset_check.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anonymize import canonical  # noqa: E402
from free_features import describe  # noqa: E402

SHOW = ("mt_ms", "t_peak", "prof_0", "prof_1", "peak_accel", "pause_frac", "mean_speed")


def main() -> None:
    rng = np.random.default_rng(0)
    for duration in (300, 800):
        for amplitude in (10, 30, 100, 400):
            t = np.linspace(0, duration, 40)
            x, y = np.linspace(0, amplitude, 40), np.zeros(40)
            feats = describe(*canonical(t, x, y, 1.0, rng))
            print(f"duration {duration} ms, amplitude {amplitude} px:",
                  {k: round(feats[k], 3) for k in SHOW} if feats else None)


if __name__ == "__main__":
    main()
