"""Phase 2b: check the main anonymizers on free-form data (SapiMouse).

Attackers are trained on the training users of Findlater and SapiMouse together (raw for the
static attacker, anonymized with the same mechanism for the adaptive attacker) and evaluated
on SapiMouse held-out users: enrol on the 3-minute session, probe the 1-minute session
(k = 25 movement segments).

Utility on held-out users (anonymized vs raw segments):
  endpoint_px / mt_err_ms   change in segment end point and duration
  kin_rho_*                 Spearman rho of per-segment kinematics
  kind_acc                  segment-type recognition (ends in click / drag / plain move),
                            LDA trained on training users

Usage: uv run python -I scripts/privacy_free.py [--seed 1]
2026-12-05 (Phase 10 gaps): --conditions takes other method:strength specs and tolerance-canonicalization names
tol_e{se}_d{sd}_s{ss} (tol_canon.tol_release with the seed; Findlater sessions are its blocks, a SapiMouse session is
one recording file); it needs --tag and writes privacy_free_sapimouse_{tag}_seed{N}.csv, never overwriting. When none:0
is not among the conditions, the static encoder is still trained on raw data (not evaluated). Without the new options
the run is as before.
       uv run python -I scripts/privacy_free.py --seed 1 --conditions downsample_low:2 combo:1 tol_e0_d0_s0.075 --tag p10
"""

import argparse
import pickle
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()  # before numpy/torch load, so the thread caps apply

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from tqdm import tqdm  # noqa: E402

from anonymize import apply  # noqa: E402
from features import resample, trial_features  # noqa: E402
from free_features import SOURCES, load, segments  # noqa: E402
from metric_attack import (TRAIN_FRACTION, embed, link, neural_scorer, split_users,  # noqa: E402
                           summarize, train)
from privacy_utility import to_sequences, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase2"
CONFIGS = [("none", 0.0), ("downsample", 8.0), ("downsample", 4.0), ("canonical", 1.0),
           ("canonical_events", 1.0)]
K, REPEATS, MAX_PER_SESSION, SEED = 25, 3, 400, 20261009
KIN = ["peak_speed", "n_submoves", "max_lateral", "path_eff"]
TOL = re.compile(r"tol_e([\d.]+)_d([\d.]+)_s([\d.]+)$")  # Phase 10 tolerance canonicalization (tol_canon.py)


def sapimouse_segments() -> tuple[list, pd.DataFrame]:
    path = ROOT / "cache" / "sapimouse" / "raw_segments.pkl"
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)  # noqa: S301 -- produced by this script
    root, pattern, name_re = SOURCES["sapimouse"]
    rng = np.random.default_rng(SEED)
    moves, meta = [], []
    for file in tqdm(sorted(root.glob(f"*/{pattern}")), desc="sapimouse"):
        match = name_re.fullmatch(file.name)
        if match is None:
            continue
        try:
            segs = segments(load(file))
        except pl.exceptions.PolarsError:
            continue
        if len(segs) > MAX_PER_SESSION:
            segs = [segs[i] for i in np.sort(rng.choice(len(segs), MAX_PER_SESSION, replace=False))]
        for index, (t, x, y, kind, _hold) in enumerate(segs):
            t, first = np.unique(t, return_index=True)
            if len(t) < 5:
                continue
            moves.append((t, x[first], y[first]))
            meta.append({"user": file.parent.name, "session": f"{file.parent.name}/{file.stem}",
                         "segment": index, "kind": kind, "session_kind": match[4]})
    frame = pd.DataFrame(meta)
    with path.open("wb") as f:
        pickle.dump((moves, frame), f)
    return moves, frame


def kinematics(moves: list) -> pd.DataFrame:
    rows = []
    for t, x, y in moves:
        tr, xr, yr = resample(t, x, y, 60)
        feats = None
        if len(tr) >= 5:
            start, goal = np.array([xr[0], yr[0]]), np.array([xr[-1], yr[-1]])
            distance = float(np.linalg.norm(goal - start))
            if distance > 0:
                feats = trial_features(tr, xr, yr, start, goal, distance)
        rows.append(feats or {})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="method:strength specs or tol_e{se}_d{sd}_s{ss} names (default: CONFIGS); needs --tag")
    parser.add_argument("--tag", default="", help="output privacy_free_sapimouse_{tag}_seed{N}.csv")
    args = parser.parse_args()
    configs = CONFIGS
    if args.conditions:
        if not args.tag:
            parser.error("--conditions needs --tag (the untagged output holds the original run)")
        configs = [(c, 0.0) if TOL.match(c) else (c.partition(":")[0], float(c.partition(":")[2]))
                   for c in args.conditions]
    stem = f"privacy_free_sapimouse_{args.tag}" if args.tag else "privacy_free_sapimouse"
    out_path = OUT / f"{stem}_seed{args.seed}.csv"
    if args.tag and out_path.exists():
        parser.error(f"{out_path.name} exists; choose another --tag")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    f_raw, f_meta = windows()
    s_raw, s_meta = sapimouse_segments()
    f_train = f_meta.user.isin(split_users(f_meta.user.unique(), TRAIN_FRACTION, args.seed)).to_numpy()
    s_train_users = split_users(s_meta.user.unique(), TRAIN_FRACTION, args.seed)
    s_train = s_meta.user.isin(s_train_users).to_numpy()
    eval_users = set(s_meta.user.unique()) - s_train_users
    labels = np.concatenate([("f:" + f_meta.user).to_numpy(), ("s:" + s_meta.user).to_numpy()])
    raw_kin = kinematics(s_raw)
    raw_end = np.array([[x[-1], y[-1]] for _t, x, y in s_raw])
    raw_mt = np.array([t[-1] - t[0] for t, _x, _y in s_raw])
    static = None
    is_train_all = np.concatenate([f_train, s_train])
    if ("none", 0.0) not in configs:  # the static attacker: the encoder trained on raw data, as in the default run
        fx, fl, fok = to_sequences(f_raw)
        sx, sl, sok = to_sequences(s_raw)
        x, length, ok = np.concatenate([fx, sx]), np.concatenate([fl, sl]), np.concatenate([fok, sok])
        static = train(x[is_train_all & ok], length[is_train_all & ok], labels[is_train_all & ok], device, args.seed)
    records = []
    for method, strength in configs:
        rng = np.random.default_rng(args.seed)
        tol = TOL.match(method)
        if tol:
            from tol_canon import tol_release  # noqa: PLC0415
            params = [float(v) for v in tol.groups()]
            f_moves = tol_release(f_raw, f_meta.session.to_numpy(), *params, seed=args.seed)
            s_moves = tol_release(s_raw, s_meta.session.to_numpy(), *params, seed=args.seed)
        else:
            f_moves = [apply(method, strength, t, x, y, rng) for t, x, y in f_raw]
            s_moves = [apply(method, strength, t, x, y, rng) for t, x, y in s_raw]
        fx, fl, fok = to_sequences(f_moves)
        sx, sl, sok = to_sequences(s_moves)
        x, length = np.concatenate([fx, sx]), np.concatenate([fl, sl])
        ok = np.concatenate([fok, sok])
        is_train = np.concatenate([f_train, s_train])
        model = train(x[is_train & ok], length[is_train & ok], labels[is_train & ok], device, args.seed)
        if method == "none":
            static = model
        sub = s_meta[sok].reset_index(drop=True)
        result = {"method": method, "strength": strength}
        for attacker, encoder in (("static", static), ("adaptive", model)):
            z = embed(encoder, sx[sok], sl[sok], device)
            part = sub[sub.user.isin(eval_users)]
            gallery = part[part.session_kind == "3min"]
            probes = part[part.session_kind == "1min"].groupby("session").filter(lambda p: len(p) >= 10)
            users, scorer = neural_scorer(z, gallery)
            probes = probes[probes.user.isin(set(users))]
            link_rng = np.random.default_rng(args.seed)
            runs = [summarize(link(scorer, users, probes, K, link_rng)) for _ in range(REPEATS)]
            result[f"{attacker}_top1"] = float(np.mean([r["top1"] for r in runs]))
            result[f"{attacker}_eer"] = float(np.mean([r["eer"] for r in runs]))
            result["chance"] = 1 / len(users)
        held = ~s_train
        end = np.array([[px[-1], py[-1]] for _t, px, py in s_moves])
        mt = np.array([t[-1] - t[0] for t, _x, _y in s_moves])
        result["endpoint_px"] = float(np.linalg.norm(end - raw_end, axis=1)[held].mean())
        result["mt_err_ms"] = float(np.abs(mt - raw_mt)[held].mean())
        kin = raw_kin if method == "none" else kinematics(s_moves)
        for column in KIN:
            pair = pd.concat([raw_kin[column], kin[column]], axis=1)[held].dropna()
            result[f"kin_rho_{column}"] = float(spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[0])
        feats = kin.fillna(kin.median())
        columns = [c for c in feats.columns if feats[c].notna().all()]
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        lda.fit(feats.loc[s_train, columns].to_numpy(), s_meta.kind[s_train])
        result["kind_acc"] = float(lda.score(feats.loc[held, columns].to_numpy(), s_meta.kind[held]))
        records.append(result)
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(out_path, index=False)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    main()
