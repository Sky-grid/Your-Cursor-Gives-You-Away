"""A dedicated attribute-inference defense: per-session duration normalization (Findlater).

Per-movement duration noise averages out over a probe of 25 movements (J5: time_warp and
duration_quant leave motor-impairment AUC near 0.75). This defense instead acts on the person:
every movement of a user's session is time-scaled so that the session's mean log duration moves a
fraction lambda toward the population mean, keeping the relative durations within the session.
The anonymizer therefore needs the whole session (server-side, at collection).

Conditions: lambda in {0.5, 1.0}, alone and followed by downsampling to 4 Hz; plus raw and
downsampling alone as references.
Measures (as in accessibility_utility.py and privacy_utility.py):
  motor-impairment AUC and age rho (adaptive and static, all features / movement time only)
  study conclusions preserved (age and motor-impairment effects)
  adaptive neural re-identification (within / cross task), movement-time error, throughput error

Usage: uv run python -I scripts/attr_session_norm.py [--seeds 1 2 3 4 5]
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

from accessibility_utility import FEATS, detection, participants, study_effects  # noqa: E402
from anonymize import downsample  # noqa: E402
from metric_attack import TRAIN_FRACTION, embed, split_users, train  # noqa: E402
from privacy_utility import kinematics, privacy, throughput, to_sequences, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase7"
CONDITIONS = [("none", 0.0), ("downsample", 4.0), ("session_norm", 0.5), ("session_norm", 1.0),
              ("ds4_session_norm", 0.5), ("ds4_session_norm", 1.0)]


def session_norm(raw: list, meta: pd.DataFrame, lam: float, ds4: bool) -> list:
    log_mt = np.log(np.array([max(t[-1] - t[0], 1.0) for t, _x, _y in raw]))
    user_mean = pd.Series(log_mt).groupby(meta.user.to_numpy()).transform("mean").to_numpy()
    scale = np.exp(lam * (log_mt.mean() - user_mean))
    rng = np.random.default_rng(0)
    out = []
    for (t, x, y), s in zip(raw, scale, strict=True):
        t2 = t[0] + (t - t[0]) * s
        out.append(downsample(t2, x, y, 4.0, rng) if ds4 else (t2, x, y))
    return out


def released(raw: list, meta: pd.DataFrame, method: str, strength: float) -> list:
    if method == "none":
        return raw
    if method == "downsample":
        rng = np.random.default_rng(0)
        return [downsample(t, x, y, strength, rng) for t, x, y in raw]
    return session_norm(raw, meta, strength, ds4=method.startswith("ds4"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw, meta = windows()
    meta = meta.reset_index(drop=True)
    meta["user"] = meta["user"].astype(str)
    people = participants()
    OUT.mkdir(parents=True, exist_ok=True)
    raw_end = np.array([[x[-1], y[-1]] for _t, x, y in raw])
    raw_mt = np.array([t[-1] - t[0] for t, _x, _y in raw])
    raw_tp = throughput(raw, meta)

    kins, moves_of, effects, utility = {}, {}, [], []
    for method, strength in CONDITIONS:
        moves = released(raw, meta, method, strength)
        moves_of[(method, strength)] = moves
        kin = kinematics(moves, meta)[FEATS].assign(user=meta.user.to_numpy(), task=meta.task.to_numpy())
        tp = throughput(moves, meta).rename("tp").reset_index()
        kin = kin.merge(tp, on="user", how="left").dropna(subset=FEATS)
        kins[(method, strength)] = kin
        effects += [r | {"method": method, "strength": strength} for r in study_effects(kin, people)]
        mt = np.array([t[-1] - t[0] for t, _x, _y in moves])
        common = raw_tp.index.intersection(tp.set_index("user").tp.index)
        utility.append({"method": method, "strength": strength, "mt_err_ms": float(np.abs(mt - raw_mt).mean()),
                        "tp_rel_err": float((np.abs(tp.set_index("user").tp[common] - raw_tp[common])
                                             / raw_tp[common]).median()),
                        "endpoint_px": float(np.linalg.norm(np.array([[x[-1], y[-1]] for _t, x, y in moves])
                                                            - raw_end, axis=1).mean())})
        print(f"  {method} {strength:g}: features done", flush=True)
    effects = pd.DataFrame(effects)
    effects.to_csv(OUT / "session_norm_effects.csv", index=False)
    pd.DataFrame(utility).to_csv(OUT / "session_norm_utility.csv", index=False)

    key = ["task", "measure", "predictor"]
    sig = effects[effects.method == "none"].set_index(key)
    sig = sig[sig.p < 0.05]
    summary = []
    for (method, strength), part in effects.groupby(["method", "strength"], sort=False):
        part = part.set_index(key).loc[sig.index]
        part["p"] = part.p.fillna(1.0)
        same = np.sign(part.beta) == np.sign(sig.beta)
        kept = (part.p < 0.05) & same
        summary.append({"method": method, "strength": strength, "preserved": float(kept.mean()),
                        "reversed": float(((part.p < 0.05) & ~same).mean()),
                        "preserved_large": float(kept[sig.beta.abs() >= 0.3].mean())})
    pd.DataFrame(summary).to_csv(OUT / "session_norm_summary.csv", index=False)

    detect, reid = [], []
    labels = meta.user.to_numpy()
    for seed in args.seeds:
        detect += detection(kins, people, seed)
        train_users = split_users(meta.user.unique(), TRAIN_FRACTION, seed)
        eval_users = set(meta.user.unique()) - train_users
        is_train = meta.user.isin(train_users).to_numpy()
        for (method, strength), moves in moves_of.items():
            x, length, ok = to_sequences(moves)
            model = train(x[is_train & ok], length[is_train & ok], labels[is_train & ok], device, seed)
            z = embed(model, x[ok], length[ok], device)
            sub = meta.loc[meta.index[ok]].reset_index(drop=True)
            for r in privacy(z, sub, eval_users, seed):
                reid.append(r | {"method": method, "strength": strength, "seed": seed})
        pd.DataFrame(detect).to_csv(OUT / "session_norm_detection.csv", index=False)
        pd.DataFrame(reid).to_csv(OUT / "session_norm_reid.csv", index=False)
        print(f"  seed {seed} done", flush=True)
    print(pd.DataFrame(summary).round(3).to_string())
    print(pd.DataFrame(utility).round(3).to_string())
    print(pd.DataFrame(detect).groupby(["features", "mode", "method", "strength"], sort=False)
          [["mi_auc", "age_rho"]].mean().round(3).to_string())
    print(pd.DataFrame(reid).groupby(["method", "strength", "protocol"]).top1.mean().unstack("protocol").round(3)
          .to_string())


if __name__ == "__main__":
    main()
