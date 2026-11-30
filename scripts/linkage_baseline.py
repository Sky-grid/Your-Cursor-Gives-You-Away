"""Phase-0 baseline linkage attack on the Findlater mouse data.

Closed-set 1:N identification as a first estimate of risk (open-set linkage comes later).
The attacker enrols each user from gallery trials and links a probe session (one block) by
summing per-trial log-probabilities over k probe trials.

Scenarios
  within  same task, enrol on block 0, probe block 1 (per task)
  cross   enrol on three tasks (both blocks), probe each block of the held-out task
Feature sets
  motor         scale-free kinematics only
  motor+device  adds screen size and median event interval (device fingerprint)

Classifier: shrinkage LDA (fast, standard for behavioural biometrics). Features are z-scored
within task using population statistics, which carry no identity information.

Usage: uv run python -I scripts/linkage_baseline.py [--features features_r60.parquet --tag r60]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "findlater"
OUT = ROOT / "results" / "phase0"
SEED = 20261009
GALLERY_SIZES = [10, 50, 100, 200, 414]
REPEATS = 5
PROBE_TRIALS = [1, 5, 10, 25]
MIN_GALLERY_TRIALS = 5
TASKS = ["Pointing", "Dragging", "Steering", "Crossing"]
NON_FEATURES = {"user", "task", "block", "trial", "screen_w", "screen_h", "median_dt", "width",
                "amplitude", "success"}
DEVICE = ["screen_w", "screen_h", "median_dt"]


def prepare(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    motor = [c for c in frame.columns if c not in NON_FEATURES]
    columns = [*motor, *DEVICE]
    data = frame.astype(dict.fromkeys(columns, float))
    for task, part in data.groupby("task"):
        values = part[columns].astype(float)
        values = values.fillna(values.median())
        mean, std = values.mean(), values.std().replace(0, 1)
        data.loc[part.index, columns] = ((values - mean) / std).clip(-6, 6).to_numpy()
    return data, motor


def rank_of_truth(model: LinearDiscriminantAnalysis, probe: pd.DataFrame, columns: list[str],
                  k: int, rng: np.random.Generator) -> list[int]:
    """Rank (1 = best) of the true user for each probe session using k random trials."""
    ranks = []
    classes = list(model.classes_)
    for (user, _task, _block), session in probe.groupby(["user", "task", "block"]):
        rows = session if len(session) <= k else session.sample(k, random_state=int(rng.integers(1e9)))
        log_prob = model.predict_log_proba(rows[columns].to_numpy()).sum(axis=0)
        order = np.argsort(-log_prob)
        ranks.append(int(np.where(np.array(classes)[order] == user)[0][0]) + 1)
    return ranks


def run(feature_file: str, sizes: list[int]) -> pd.DataFrame:
    frame = pd.read_parquet(CACHE / feature_file)
    data, motor = prepare(frame)
    feature_sets = {"motor": motor, "motor+device": [*motor, *DEVICE]}
    users = np.array(sorted(data.user.unique()))
    rng = np.random.default_rng(SEED)
    splits = [(f"within:{t}", (data.task == t) & (data.block == 0), (data.task == t) & (data.block == 1))
              for t in TASKS]
    splits += [(f"cross:{t}", data.task != t, data.task == t) for t in TASKS]
    records = []
    for n in sizes:
        for repeat in range(REPEATS if n < len(users) else 1):
            chosen = set(rng.choice(users, size=n, replace=False))
            subset = data[data.user.isin(chosen)]
            for name, gallery_mask, probe_mask in splits:
                gallery = subset[gallery_mask.loc[subset.index]]
                # Enrol only users with enough gallery trials; probe only enrolled users.
                counts = gallery.user.value_counts()
                enrolled = set(counts[counts >= MIN_GALLERY_TRIALS].index)
                gallery = gallery[gallery.user.isin(enrolled)]
                probe = subset[probe_mask.loc[subset.index] & subset.user.isin(enrolled)]
                for set_name, columns in feature_sets.items():
                    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
                    model.fit(gallery[columns].to_numpy(), gallery.user.to_numpy())
                    for k in PROBE_TRIALS:
                        ranks = np.array(rank_of_truth(model, probe, columns, k, rng))
                        records.append({
                            "n_users": n, "repeat": repeat, "scenario": name.split(":")[0],
                            "task": name.split(":")[1], "features": set_name, "k": k,
                            "top1": float(np.mean(ranks == 1)), "top5": float(np.mean(ranks <= 5)),
                            "chance": 1 / len(enrolled), "enrolled": len(enrolled),
                            "sessions": len(ranks),
                        })
            print(f"n={n} repeat={repeat} done", flush=True)
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="features.parquet")
    parser.add_argument("--tag", default="")
    parser.add_argument("--sizes", type=int, nargs="+", default=GALLERY_SIZES)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    results = run(args.features, args.sizes)
    results.to_csv(OUT / f"linkage_baseline{suffix}.csv", index=False)
    summary = (results.groupby(["scenario", "features", "n_users", "k"])[["top1", "top5", "chance"]]
               .mean().round(3).reset_index())
    summary.to_csv(OUT / f"linkage_baseline{suffix}_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
