"""Phase 2: privacy-utility trade-off of trajectory anonymizers on the Findlater data.

For each anonymizer and strength (anonymize.LEVELS, plus "none"):
  privacy  neural linkage (metric_attack) on held-out users, k = 25 probe movements:
             static   encoder trained on raw training-user data
             adaptive encoder retrained on anonymized training-user data (knows the mechanism)
           Both gallery and probe are anonymized (data anonymized at collection).
  utility  on held-out users, anonymized vs raw:
             endpoint_px      distance between anonymized and raw movement end points
             mt_err_ms        absolute change in movement duration
             tp_rel_err       relative change of each user's effective Fitts throughput
                              (Pointing; per (A, W) condition, We = 4.133 SD of end points)
             task_acc         task recognition (4 tasks) from anonymized movement features,
                              LDA trained on training users
             kin_rho_*        Spearman correlation between raw and anonymized per-trial
                              kinematics (peak speed, submovements, max lateral, path efficiency)

Usage: uv run python -I scripts/privacy_utility.py [--seed 1] [--methods ...]
       uv run python -I scripts/privacy_utility.py --seed 1 --configs downsample:6 downsample:7 --tag _mid
--configs runs only the given method:strength pairs (strengths need not be in anonymize.LEVELS; "none" always runs
first, as before; since 2026-12-05 any method of anonymize.METHODS, e.g. the published baselines of anonymize.PRIOR). It needs --tag, and an existing output file is not overwritten (2026-12-01, mid-rate runs).
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()  # before numpy/torch load, so the thread caps apply

import numpy as np  # noqa: E402
import pandas as pd
import polars as pl
import torch
from scipy.stats import spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anonymize import LEVELS, METHODS, apply  # noqa: E402
from features import KEYS, resample, trial_features, window_end  # noqa: E402
from metric_attack import (TRAIN_FRACTION, embed, link, neural_scorer, protocols,  # noqa: E402
                           split_users, summarize, train)
from sequences import CHANNELS, MAX_STEPS, encode  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "findlater"
OUT = ROOT / "results" / "phase2"
K = 25
REPEATS = 3
KIN = ["peak_speed", "n_submoves", "max_lateral", "path_eff"]
FEATURE_HZ = 60


def windows() -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], pd.DataFrame]:
    """Raw movement windows per Findlater trial (cached)."""
    path = CACHE / "windows.pkl"
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)  # noqa: S301 -- produced by this script
    trials = pd.read_parquet(CACHE / "trials.parquet").set_index(KEYS)
    events = pl.read_parquet(CACHE / "events.parquet").sort([*KEYS, "t"])
    moves = events.filter(pl.col("event") == "mousemove").group_by(KEYS, maintain_order=True).agg(
        "t", "x", "y")
    last = {e: {tuple(r[:4]): r[4] for r in events.filter(pl.col("event") == e).group_by(KEYS).agg(
        pl.col("t").max()).iter_rows()} for e in ("mousedown", "mouseup")}
    arrays, meta = [], []
    for row in tqdm(moves.iter_rows(), total=moves.height, desc="windows"):
        key = tuple(row[:4])
        info = trials.loc[key]
        t, x, y = (np.asarray(row[i], dtype=float) for i in (4, 5, 6))
        begin = info["start_area_active_ms"] if pd.notna(info["start_area_active_ms"]) else t[0]
        end = window_end(key[1], last["mousedown"].get(key), last["mouseup"].get(key),
                         float(info["end_ms"]))
        keep = (t >= begin) & (t <= end)
        if keep.sum() < 5:
            continue
        t, x, y = t[keep], x[keep], y[keep]
        t, first = np.unique(t, return_index=True)  # drop duplicate timestamps
        arrays.append((t, x[first], y[first]))
        meta.append(dict(zip(KEYS, key, strict=True)) | {
            "session": f"{key[0]}/{key[1]}/{key[2]}", "session_date": None,
            "target_x": info["target_x"], "target_y": info["target_y"], "width": info["width"],
            "amplitude": info["amplitude"], "start_x": info["start_x"], "start_y": info["start_y"]})
    frame = pd.DataFrame(meta)
    frame["user"] = frame["user"].astype(str)
    with path.open("wb") as f:
        pickle.dump((arrays, frame), f)
    return arrays, frame


def anonymized(raw: list, method: str, strength: float, seed: int) -> list:
    rng = np.random.default_rng(seed)
    return [apply(method, strength, t, x, y, rng) for t, x, y in raw]


def to_sequences(moves: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.zeros((len(moves), MAX_STEPS, CHANNELS), dtype=np.float32)
    length = np.zeros(len(moves), dtype=np.int64)
    ok = np.zeros(len(moves), dtype=bool)
    for i, (t, px, py) in enumerate(moves):
        steps = encode(t, px, py)
        if steps is None:
            continue
        x[i, : len(steps)] = np.clip(steps, -60, 60)
        length[i] = len(steps)
        ok[i] = True
    return x, length, ok


def kinematics(moves: list, meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (t, x, y), info in zip(moves, meta.itertuples(index=False), strict=True):
        tr, xr, yr = resample(t, x, y, FEATURE_HZ)
        feats = None
        if len(tr) >= 5 and info.amplitude:
            start = np.array([info.start_x, info.start_y], dtype=float)
            goal = np.array([info.target_x, info.target_y], dtype=float)
            feats = trial_features(tr, xr, yr, start, goal, float(info.amplitude))
        rows.append(feats or {})
    return pd.DataFrame(rows, index=meta.index)


def throughput(moves: list, meta: pd.DataFrame) -> pd.Series:
    """Effective throughput (bits/s) per user on Pointing trials."""
    pointing = meta.index[meta.task == "Pointing"]
    rows = []
    for i in pointing:
        t, x, y = moves[i]
        info = meta.loc[i]
        axis = np.array([info.target_x - info.start_x, info.target_y - info.start_y])
        norm = np.linalg.norm(axis)
        if norm == 0:
            continue
        unit = axis / norm
        end = np.array([x[-1] - info.start_x, y[-1] - info.start_y])
        rows.append({"user": info.user, "a": info.amplitude, "w": info.width,
                     "along": float(end @ unit), "mt": (t[-1] - t[0]) / 1000.0})
    frame = pd.DataFrame(rows)
    per = frame.groupby(["user", "a", "w"]).agg(sd=("along", "std"), ae=("along", "mean"),
                                                 mt=("mt", "mean"))
    per["we"] = 4.133 * per.sd.clip(lower=1e-6)
    per["tp"] = np.log2(per.ae.clip(lower=1) / per.we + 1) / per.mt
    return per.groupby("user").tp.mean()


def privacy(z: np.ndarray, meta: pd.DataFrame, eval_users: set[str], seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    sub = meta[meta.user.isin(eval_users)]
    records = []
    for protocol, group, gallery_mask, probe_mask in protocols("findlater", sub):
        gallery = sub[gallery_mask.loc[sub.index]]
        counts = gallery.user.value_counts()
        enrolled = set(counts[counts >= 5].index)
        gallery = gallery[gallery.user.isin(enrolled)]
        probes = sub[probe_mask.loc[sub.index] & sub.user.isin(enrolled)]
        probes = probes.groupby("session").filter(lambda p: len(p) >= 5)
        users, scorer = neural_scorer(z, gallery)
        for repeat in range(REPEATS):
            records.append(summarize(link(scorer, users, probes, K, rng), protocol=protocol,
                                     group=group, repeat=repeat, chance=1 / len(users)))
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--methods", nargs="+", default=["none", *LEVELS])
    parser.add_argument("--tag", default="")
    parser.add_argument("--configs", nargs="+", default=None, metavar="METHOD:STRENGTH",
                        help="run only these pairs (plus none), e.g. downsample:6 downsample:7; needs --tag")
    args = parser.parse_args()
    if args.configs:
        if not args.tag:
            parser.error("--configs needs --tag (the untagged files hold the original runs)")
        if (OUT / f"privacy_utility_seed{args.seed}{args.tag}.csv").exists():
            parser.error(f"privacy_utility_seed{args.seed}{args.tag}.csv exists; choose another --tag")
        pairs = []
        for spec in args.configs:
            method, _, strength = spec.partition(":")
            if method not in METHODS or not strength:  # METHODS since 2026-12-05 (published baselines, not in LEVELS)
                parser.error(f"{spec!r}: expected method:strength with a method of anonymize.METHODS")
            pairs.append((method, float(strength)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw, meta = windows()
    train_users = split_users(meta.user.unique(), TRAIN_FRACTION, args.seed)
    is_train = meta.user.isin(train_users).to_numpy()
    eval_users = set(meta.user.unique()) - train_users
    raw_kin = kinematics(raw, meta)
    raw_tp = throughput(raw, meta)
    raw_end = np.array([[x[-1], y[-1]] for _t, x, y in raw])
    raw_mt = np.array([t[-1] - t[0] for t, _x, _y in raw])
    raw_x, raw_len, raw_ok = to_sequences(raw)
    labels = meta.user.to_numpy()
    static_model = train(raw_x[is_train & raw_ok], raw_len[is_train & raw_ok],
                         labels[is_train & raw_ok], device, args.seed)
    configs = [("none", 0.0)] + (pairs if args.configs else
                                 [(m, s) for m in args.methods if m != "none" for s in LEVELS[m]])
    records = []
    OUT.mkdir(parents=True, exist_ok=True)
    for method, strength in configs:
        started = time.time()
        moves = raw if method == "none" else anonymized(raw, method, strength, args.seed)
        x, length, ok = to_sequences(moves)
        index = meta.index[ok]
        sub = meta.loc[index].reset_index(drop=True)
        result = {"method": method, "strength": strength}
        # Privacy: static and adaptive attackers.
        z_static = embed(static_model, x[ok], length[ok], device)
        adaptive = static_model if method == "none" else train(
            x[is_train & ok], length[is_train & ok], labels[is_train & ok], device, args.seed)
        z_adaptive = z_static if method == "none" else embed(adaptive, x[ok], length[ok], device)
        for attacker, z in (("static", z_static), ("adaptive", z_adaptive)):
            frame = pd.DataFrame(privacy(z, sub, eval_users, args.seed))
            for protocol, part in frame.groupby("protocol"):
                name = protocol.replace("findlater-", "")
                result[f"{attacker}_{name}_top1"] = part.top1.mean()
                result[f"{attacker}_{name}_eer"] = part.eer.mean()
        # Utility on held-out users.
        held = ~is_train
        end = np.array([[px[-1], py[-1]] for _t, px, py in moves])
        mt = np.array([t[-1] - t[0] for t, _x, _y in moves])
        result["endpoint_px"] = float(np.linalg.norm(end - raw_end, axis=1)[held].mean())
        result["mt_err_ms"] = float(np.abs(mt - raw_mt)[held].mean())
        tp = throughput(moves, meta)
        common = raw_tp.index.intersection(tp.index).intersection(pd.Index(sorted(eval_users)))
        result["tp_rel_err"] = float((np.abs(tp[common] - raw_tp[common]) / raw_tp[common]).median())
        kin = raw_kin if method == "none" else kinematics(moves, meta)
        for column in KIN:
            pair = pd.concat([raw_kin[column], kin[column]], axis=1).loc[held].dropna()
            result[f"kin_rho_{column}"] = float(spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[0])
        feats = kin.fillna(kin.median())
        columns = [c for c in feats.columns if feats[c].notna().all()]
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        lda.fit(feats.loc[is_train, columns].to_numpy(), meta.task[is_train])
        result["task_acc"] = float(lda.score(feats.loc[held, columns].to_numpy(), meta.task[held]))
        result["minutes"] = round((time.time() - started) / 60, 1)
        records.append(result)
        pd.DataFrame(records).to_csv(OUT / f"privacy_utility_seed{args.seed}{args.tag}.csv", index=False)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    main()
