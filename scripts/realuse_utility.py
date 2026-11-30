"""Next step "real-use utility": activity recognition on daily-use data before and after anonymization.

Bogazici (BOUN) logs label every event with the activity of the foreground application:
browsing, development, office, file system, gaming, entertainment. Gaming and entertainment are
merged ("media"); one stray label is dropped. An analytics provider would want to know what users
are doing; we ask whether that survives each defense.

Unit: a window of W consecutive segments from one user, day and activity. Features: mean and SD of
the per-segment motor features (free_features.describe) plus the shares of click and drag segments.
Classifier: histogram gradient boosting. User-disjoint split (60% / 40% of the 19 users, per seed).
  adaptive  trained on anonymized training users (knows the defense)
  static    trained on raw training users
Metrics: balanced accuracy and macro-F1 over the five activities on held-out users.

Usage: uv run python -I scripts/realuse_utility.py [--seeds 1 2 3 4 5]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, f1_score  # noqa: E402

from anonymize import apply  # noqa: E402
from bogazici import raw_segments  # noqa: E402
from free_features import describe  # noqa: E402
from metric_attack import TRAIN_FRACTION, split_users  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "bogazici"
OUT = ROOT / "results" / "phase7"
W = 10
CONDITIONS = [("none", 0.0), ("uniform_clock", 60.0), ("downsample", 8.0), ("downsample", 4.0),
              ("downsample_low", 2.0), ("canonical_dst", 1.0), ("canonical", 1.0), ("time_warp", 0.4),
              ("ds4_time_warp", 0.4)]
LABELS = {"browsing": "browsing", "development": "development", "office": "office",
          "file system": "file system", "gaming": "media", "entertainment": "media"}
FEATS = ["log_mt", "path_eff", "peak_speed", "mean_speed", "t_peak", "n_submoves", "max_lateral",
         "mean_lateral", "overshoot", "end_speed_sd", "peak_accel", "peak_decel", "pause_frac", "turn_mean",
         "dir_sin", "dir_cos"]


def segment_features(moves: list, method: str, strength: float) -> pd.DataFrame:
    path = CACHE / f"realuse_{method}_{strength:g}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    rng = np.random.default_rng(0)
    released = moves if method == "none" else [apply(method, strength, t, x, y, rng) for t, x, y in moves]
    frame = pd.DataFrame([describe(t, x, y) or {} for t, x, y in released])
    frame = frame.reindex(columns=FEATS)
    frame.to_parquet(path)
    return frame


def windows_of(feats: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    data = feats.assign(user=meta.user.to_numpy(), day=meta.session.to_numpy(), label=meta.label.to_numpy(),
                        click=(meta.kind == "PC").to_numpy().astype(float),
                        drag=(meta.kind == "DD").to_numpy().astype(float)).dropna(subset=FEATS)
    data["chunk"] = data.groupby(["user", "day", "label"]).cumcount() // W
    grouped = data.groupby(["user", "day", "label", "chunk"])
    counts = grouped.size()
    agg = grouped[FEATS + ["click", "drag"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg[counts.reindex(agg.index) == W].reset_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = parser.parse_args()
    moves, meta = raw_segments()
    meta = meta.reset_index(drop=True)
    meta["label"] = meta.app.map(LABELS)
    keep = meta.label.notna().to_numpy()
    moves = [m for m, k in zip(moves, keep, strict=True) if k]
    meta = meta[keep].reset_index(drop=True)
    units = {}
    for method, strength in CONDITIONS:
        units[(method, strength)] = windows_of(segment_features(moves, method, strength), meta)
        print(f"  {method} {strength:g}: {len(units[(method, strength)])} windows", flush=True)
    columns = [c for c in units[("none", 0.0)].columns if c not in ("user", "day", "label", "chunk")]
    records = []
    users = np.array(sorted(meta.user.unique()))
    for seed in args.seeds:
        train_users = split_users(users, TRAIN_FRACTION, seed)
        raw = units[("none", 0.0)]
        static = HistGradientBoostingClassifier(random_state=seed, class_weight="balanced").fit(
            raw.loc[raw.user.isin(train_users), columns], raw.label[raw.user.isin(train_users)])
        for (method, strength), data in units.items():
            train = data.user.isin(train_users)
            adaptive = static if method == "none" else HistGradientBoostingClassifier(
                random_state=seed, class_weight="balanced").fit(data.loc[train, columns], data.label[train])
            test = data[~train]
            for mode, model in (("adaptive", adaptive), ("static", static)):
                if mode == "static" and method == "none":
                    continue
                pred = model.predict(test[columns])
                records.append({"seed": seed, "method": method, "strength": strength, "mode": mode,
                                "windows": len(test), "bal_acc": balanced_accuracy_score(test.label, pred),
                                "macro_f1": f1_score(test.label, pred, average="macro"),
                                "chance": 1 / test.label.nunique()})
        pd.DataFrame(records).to_csv(OUT / "realuse_utility.csv", index=False)
        print(f"  seed {seed} done", flush=True)
    frame = pd.DataFrame(records)
    print(frame.groupby(["mode", "method", "strength"], sort=False)[["bal_acc", "macro_f1"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
