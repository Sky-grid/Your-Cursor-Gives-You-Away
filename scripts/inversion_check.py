"""Is partial motor canonicalization (alpha < 1) invertible? A direct check.

canonical(alpha) maps a movement x (on a uniform 60 Hz clock) to
    x' = (1 - alpha) x + alpha x_mj,
where x_mj is the minimum-jerk trajectory with the same start point, end point and duration.
Those three are unchanged in x', so anyone can recompute x_mj from x' and invert:
    x = (x' - alpha x_mj) / (1 - alpha).
If that holds, alpha < 1 removes no information: an attacker trained on raw data should link
the inverted data as well as the raw data.

Evaluation: static attacker (trained on raw data of the training users, seed 1) on the
held-out Findlater users, k = 25, for raw, anonymized and inverted data.
Also reports the reconstruction error (px) of the inversion.

Usage: uv run python -I scripts/inversion_check.py [--seed 1]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from anonymize import canonical, minimum_jerk  # noqa: E402
from metric_attack import TRAIN_FRACTION, embed, split_users, train  # noqa: E402
from privacy_utility import privacy, to_sequences, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase2"
ALPHAS = [0.25, 0.5, 0.75]


def invert(t: np.ndarray, x: np.ndarray, y: np.ndarray, alpha: float) -> tuple:
    mx, my = minimum_jerk(t, x, y)  # endpoints and duration are preserved by canonical()
    return t, (x - alpha * mx) / (1 - alpha), (y - alpha * my) / (1 - alpha)


def on_grid(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple:
    return canonical(t, x, y, 0.0, np.random.default_rng(0))  # alpha 0: just the 60 Hz clock


def score(model, moves: list, meta: pd.DataFrame, eval_users: set, seed: int, device: str) -> dict:
    x, length, ok = to_sequences(moves)
    sub = meta[ok].reset_index(drop=True)
    frame = pd.DataFrame(privacy(embed(model, x[ok], length[ok], device), sub, eval_users, seed))
    return {f"{p.replace('findlater-', '')}_{m}": part[m].mean()
            for p, part in frame.groupby("protocol") for m in ("top1", "eer")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw, meta = windows()
    train_users = split_users(meta.user.unique(), TRAIN_FRACTION, args.seed)
    eval_users = set(meta.user.unique()) - train_users
    grid = [on_grid(t, x, y) for t, x, y in raw]
    x, length, ok = to_sequences(raw)
    is_train = meta.user.isin(train_users).to_numpy()
    model = train(x[is_train & ok], length[is_train & ok], meta.user.to_numpy()[is_train & ok],
                  device, args.seed)
    rows = [{"data": "raw", "alpha": 0.0} | score(model, raw, meta, eval_users, args.seed, device),
            {"data": "raw on 60 Hz clock", "alpha": 0.0}
            | score(model, grid, meta, eval_users, args.seed, device)]
    rng = np.random.default_rng(args.seed)
    for alpha in ALPHAS:
        anonymized = [canonical(t, px, py, alpha, rng) for t, px, py in raw]
        inverted = [invert(t, px, py, alpha) for t, px, py in anonymized]
        error = np.mean([np.max(np.hypot(ix - gx, iy - gy))
                         for (_t, ix, iy), (_g, gx, gy) in zip(inverted, grid, strict=True)])
        rows.append({"data": "anonymized", "alpha": alpha}
                    | score(model, anonymized, meta, eval_users, args.seed, device))
        rows.append({"data": "inverted", "alpha": alpha, "max_error_px": float(error)}
                    | score(model, inverted, meta, eval_users, args.seed, device))
        print(rows[-2], rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / f"inversion_check_seed{args.seed}.csv", index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
