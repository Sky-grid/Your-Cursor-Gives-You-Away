"""Priority 5: accessibility analytics utility of anonymized trajectories (Findlater).

The Findlater ASSETS 2020 dataset was collected to study how age and motor ability shape input
performance. Its questionnaire gives, per participant, age and a self-reported motor impairment
(414 desktop users: 197 with, 217 without). Two real analyses are rerun on anonymized data:

U1  study-level conclusions (all 414 users, no training)
    For each task and measure, per-user means are regressed on motor impairment (0/1) and age
    (decades): y_z = b0 + b_mi * MI + b_age * age/10, with y z-scored within each condition so
    the coefficients are standardized effects. A raw-data effect with p < .05 is "preserved" when
    the anonymized effect has the same sign and p < .05, "lost" when p >= .05 and "reversed" when
    it is significant with the opposite sign.

U2  accessibility detection (5 user splits, held-out users)
    A probe is 25 random movements of one user. Per-trial features are z-scored within each task
    (train-user statistics), then the mean and SD over the probe form the probe vector.
      mi   logistic regression -> motor impairment; AUC on held-out probes
      age  ridge regression -> age; Spearman rho and MAE on held-out probes
    adaptive: models trained on the anonymized training users; static: trained on raw data.
    Feature sets: "all" (kinematic features) and "mt_only" (log movement time only), which shows
    how much of the signal is kept by the duration that every defense here preserves.

Note the dual reading of U2: detecting motor impairment enables adaptive interfaces, but it is
also inference of a health attribute, i.e. a privacy risk beyond re-identification.

All anonymizers used here are deterministic, so features are computed once per condition and
cached (cache/findlater/kin_<method>_<strength>.parquet).

Usage: uv run python -I scripts/accessibility_utility.py [--seeds 1 2 3 4 5]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from anonymize import apply  # noqa: E402
from metric_attack import TRAIN_FRACTION, split_users  # noqa: E402
from privacy_utility import kinematics, throughput, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "findlater"
OUT = ROOT / "results" / "phase5"
CONDITIONS = [("none", 0.0), ("uniform_clock", 60.0), ("downsample", 8.0), ("downsample", 4.0),
              ("downsample_low", 2.0), ("downsample_low", 1.0), ("canonical_dst", 4.0),
              ("canonical_dst", 2.0), ("canonical_dst", 1.0), ("canonical", 1.0)]
MEASURES = ["log_mt", "n_submoves", "path_eff", "peak_speed", "max_lateral", "overshoot",
            "end_speed_sd", "t_peak"]
FEATS = ["log_mt", "path_eff", "peak_speed", "mean_speed", "t_peak", "n_submoves", "max_lateral",
         "mean_lateral", "overshoot", "end_speed_sd", "peak_accel", "peak_decel", "pause_frac",
         "turn_mean"]
K, PROBES, MIN_TRIALS = 25, 5, 10


def participants() -> pd.DataFrame:
    q = pd.read_csv(ROOT / "data" / "findlater" / "ParticipantQuestionnaireData N=735.csv")
    q = q[q.DeviceType == "DESKTOP"]
    q = q.set_index(q.ParticipantId.astype(str))
    return pd.DataFrame({"mi": q.SelfReportMotorImpairment.astype(float), "age": q.Age.astype(float)})


def condition_features(raw: list, meta: pd.DataFrame, method: str, strength: float) -> pd.DataFrame:
    path = CACHE / f"kin_{method}_{strength:g}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    rng = np.random.default_rng(0)  # unused: all conditions here are deterministic
    moves = raw if method == "none" else [apply(method, strength, t, x, y, rng) for t, x, y in raw]
    kin = kinematics(moves, meta)[FEATS].assign(user=meta.user.to_numpy(), task=meta.task.to_numpy())
    tp = throughput(moves, meta).rename("tp").reset_index()
    out = kin.merge(tp, on="user", how="left")
    out.to_parquet(path)
    return out


def ols(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    design = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    dof = len(y) - design.shape[1]
    cov = resid @ resid / dof * np.linalg.inv(design.T @ design)
    se = np.sqrt(np.diag(cov))
    p = 2 * stats.t.sf(np.abs(beta / se), dof)
    return beta[1:], se[1:], p[1:]


def study_effects(kin: pd.DataFrame, people: pd.DataFrame) -> list[dict]:
    rows = []
    cells = [(task, m) for task in sorted(kin.task.unique()) for m in MEASURES] + [("Pointing", "tp")]
    for task, measure in cells:
        sub = kin[kin.task == task].dropna(subset=[measure])
        counts = sub.groupby("user")[measure].count()
        means = sub.groupby("user")[measure].mean()[counts >= MIN_TRIALS]
        data = people.join(means.rename("y"), how="inner").dropna()
        y = (data.y - data.y.mean()) / data.y.std()
        beta, se, p = ols(y.to_numpy(), np.column_stack([data.mi, data.age / 10]))
        for i, predictor in enumerate(("mi", "age")):
            rows.append({"task": task, "measure": measure, "predictor": predictor, "beta": beta[i],
                         "se": se[i], "p": p[i], "n": len(data)})
    return rows


def probe_vectors(kin: pd.DataFrame, users: set[str], stats_rows: pd.DataFrame, cols: list[str],
                  rng: np.random.Generator) -> tuple[np.ndarray, list[str]]:
    mean = stats_rows.groupby("task")[cols].mean()
    sd = stats_rows.groupby("task")[cols].std().replace(0, 1)
    sub = kin[kin.user.isin(users)]
    z = (sub[cols] - mean.loc[sub.task].to_numpy()) / sd.loc[sub.task].to_numpy()
    z = z.assign(user=sub.user.to_numpy())
    vectors, owners = [], []
    for user, part in z.groupby("user"):
        values = part[cols].to_numpy()
        if len(values) < K:
            continue
        for _ in range(PROBES):
            pick = values[rng.choice(len(values), K, replace=False)]
            vectors.append(np.concatenate([pick.mean(0), pick.std(0)]))
            owners.append(user)
    return np.asarray(vectors), owners


def detection(kins: dict, people: pd.DataFrame, seed: int) -> list[dict]:
    users = sorted(set(kins[("none", 0.0)].user))
    train_users = split_users(np.array(users), TRAIN_FRACTION, seed)
    eval_users = set(users) - train_users
    rows = []
    for feature_set, cols in (("all", FEATS), ("mt_only", ["log_mt"])):
        def fit(kin, cols=cols):
            rng = np.random.default_rng(seed)
            train_rows = kin[kin.user.isin(train_users)]
            x, owners = probe_vectors(kin, train_users, train_rows, cols, rng)
            info = people.loc[owners]
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
            reg = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            return clf.fit(x, info.mi.to_numpy()), reg.fit(x, info.age.to_numpy()), train_rows

        raw_models = fit(kins[("none", 0.0)])
        for (method, strength), kin in kins.items():
            adaptive = fit(kin)
            for mode, (clf, reg, train_rows) in (("adaptive", adaptive), ("static", raw_models)):
                if mode == "static" and method == "none":
                    continue
                rng = np.random.default_rng(seed + 1000)
                x, owners = probe_vectors(kin, eval_users, train_rows, cols, rng)
                info = people.loc[owners]
                age_hat = reg.predict(x)
                rows.append({"seed": seed, "method": method, "strength": strength, "mode": mode,
                             "features": feature_set, "probes": len(owners),
                             "mi_auc": roc_auc_score(info.mi, clf.predict_proba(x)[:, 1]),
                             "age_rho": stats.spearmanr(info.age, age_hat).statistic,
                             "age_mae": float(np.mean(np.abs(info.age - age_hat)))})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="method:strength list (none:0 is always added); default: CONDITIONS")
    parser.add_argument("--tag", default="", help="suffix for the output files")
    args = parser.parse_args()
    conditions = CONDITIONS if args.conditions is None else [("none", 0.0)] + [
        (c.split(":")[0], float(c.split(":")[1])) for c in args.conditions if not c.startswith("none")]
    raw, meta = windows()
    meta = meta.reset_index(drop=True)
    meta["user"] = meta["user"].astype(str)
    people = participants()
    OUT.mkdir(parents=True, exist_ok=True)

    kins, effects = {}, []
    for method, strength in conditions:
        kin = condition_features(raw, meta, method, strength).dropna(subset=FEATS)
        kins[(method, strength)] = kin
        for r in study_effects(kin, people):
            effects.append(r | {"method": method, "strength": strength})
        print(f"  features {method} {strength:g}: {len(kin)} trials", flush=True)
    effects = pd.DataFrame(effects)
    effects.to_csv(OUT / f"study_effects{args.tag}.csv", index=False)

    detect = []
    for seed in args.seeds:
        detect += detection(kins, people, seed)
        pd.DataFrame(detect).to_csv(OUT / f"detection{args.tag}.csv", index=False)
        print(f"  detection seed {seed} done", flush=True)

    # Summaries
    key = ["task", "measure", "predictor"]
    raw_eff = effects[effects.method == "none"].set_index(key)
    sig = raw_eff[raw_eff.p < 0.05]
    summary = []
    for (method, strength), part in effects.groupby(["method", "strength"], sort=False):
        part = part.set_index(key).loc[sig.index]
        part["p"] = part.p.fillna(1.0)  # constant measure (e.g. one submovement): effect lost
        same = np.sign(part.beta) == np.sign(sig.beta)
        kept = (part.p < 0.05) & same
        large = sig.beta.abs() >= 0.3
        summary.append({"method": method, "strength": strength, "raw_sig": len(sig),
                        "preserved": float(kept.mean()),
                        "lost": float((part.p >= 0.05).mean()),
                        "reversed": float(((part.p < 0.05) & ~same).mean()),
                        "preserved_large": float(kept[large].mean()), "n_large": int(large.sum()),
                        "beta_ratio_median": float((part.beta / sig.beta).median())})
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / f"study_summary{args.tag}.csv", index=False)
    print(summary.round(3).to_string())
    print(pd.DataFrame(detect).groupby(["features", "mode", "method", "strength"], sort=False)
          [["mi_auc", "age_rho", "age_mae"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
