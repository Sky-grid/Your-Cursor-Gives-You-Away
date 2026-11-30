"""Priority 4b: long-term linkage on the Bogazici (BOUN) mouse dynamics dataset.

Data: 19 users, each with 10 day-long recordings in users/<u>/training (one CSV per day,
client_timestamp in seconds, x, y, button, state, window). The internal/external test
sessions of the authentication benchmark are not used.

Segments: same segmentation as free_features.segments (pause > 300 ms or button event,
100-4000 ms, >= 40 px), at most 400 random segments per day (seeded), cached.

Attackers (all trained on Findlater training users only; Bogazici is unseen):
  neural  our encoder (60 Hz sequences, CosFace)
  fcn     SapiMouse FCN (raw |dx|,|dy| event blocks)
  lda     shrinkage LDA on the 60 Hz motor features, trained on the Bogazici gallery

Protocols (all 19 users enrolled; chance 1/19):
  enrol1  enrol on each user's first recording day; probe each later day, by gap in days
  enrol3  enrol on the first three days; probe each later day, by gap from the third day

Usage: uv run python -I scripts/bogazici.py --seed N
"""

import argparse
import datetime as dt
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from tqdm import tqdm  # noqa: E402

from free_features import describe, segments  # noqa: E402
from linkage_free import prepare as prepare_segments  # noqa: E402
from metric_attack import TRAIN_FRACTION, embed, link, load, neural_scorer, split_users, summarize, train  # noqa: E402
from prior_attackers import FcnScorer, diffs, train_fcn  # noqa: E402
from privacy_utility import to_sequences, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "bogazici" / "extracted" / "boun-mouse-dynamics-dataset" / "users"
CACHE = ROOT / "cache" / "bogazici"
OUT = ROOT / "results" / "phase4"
PER_DAY, K, REPEATS, SEED_SEGMENTS = 400, 25, 3, 20261009
GAP_BINS = [(1, 3, "1-3 days"), (4, 7, "4-7 days"), (8, 14, "8-14 days"), (15, 10**4, ">14 days")]


def raw_segments() -> tuple[list, pd.DataFrame]:
    path = CACHE / "raw_segments.pkl"
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)  # noqa: S301 -- produced by this script
    rng = np.random.default_rng(SEED_SEGMENTS)
    moves, meta = [], []
    files = sorted(SRC.glob("user*/training/*.csv"))
    for file in tqdm(files, desc="bogazici days"):
        frame = pl.read_csv(file, schema_overrides={"client_timestamp": pl.Float64, "x": pl.Float64,
                                                     "y": pl.Float64}, ignore_errors=True)
        frame = frame.drop_nulls(["client_timestamp", "x", "y"]).filter(
            (pl.col("x") >= 0) & (pl.col("y") >= 0) & (pl.col("x") < 10000) & (pl.col("y") < 10000))
        start = frame["client_timestamp"][0]
        frame = frame.with_columns((pl.col("client_timestamp") * 1000).alias("t"))
        segs = segments(frame.select(["t", "x", "y", "state"]))
        apps = frame["window"].to_numpy()
        times = frame["t"].to_numpy()
        if len(segs) > PER_DAY:
            segs = [segs[i] for i in np.sort(rng.choice(len(segs), PER_DAY, replace=False))]
        user = file.parent.parent.name
        day = dt.datetime.fromtimestamp(start, dt.UTC).date()
        for index, (t, x, y, kind, _hold) in enumerate(segs):
            t, first = np.unique(t, return_index=True)
            if len(t) < 5:
                continue
            app = apps[np.searchsorted(times, t[0])] if len(apps) else ""
            moves.append((t, x[first], y[first]))
            meta.append({"user": user, "session": f"{user}/{file.stem}", "session_date": day,
                         "segment": index, "kind": kind, "app": app})
    frame = pd.DataFrame(meta)
    CACHE.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump((moves, frame), f)
    return moves, frame


def bogazici_protocols(meta: pd.DataFrame) -> list[tuple[str, str, pd.Series, pd.Series]]:
    days = meta.groupby("user").session_date.apply(lambda s: sorted(s.unique()))
    rank = meta.apply(lambda r: days[r.user].index(r.session_date), axis=1)
    date = pd.to_datetime(meta.session_date)
    out = []
    for name, n_enrol in (("enrol1", 1), ("enrol3", 3)):
        last = meta.user.map({u: pd.Timestamp(d[n_enrol - 1]) for u, d in days.items()})
        gap = (date - last).dt.days
        gallery = rank < n_enrol
        for low, high, label in GAP_BINS:
            out.append((name, label, gallery, (rank >= n_enrol) & (gap >= low) & (gap <= high)))
    return out


def lda_scorer(feats: pd.DataFrame, columns: list[str], gallery: pd.DataFrame):
    rows = feats.loc[gallery.index]
    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
        rows[columns].to_numpy(), rows.user.to_numpy())
    matrix = feats[columns].to_numpy()

    def scores_of(probe_rows: pd.DataFrame) -> np.ndarray:
        return model.predict_log_proba(matrix[probe_rows.index]).mean(0)
    return list(model.classes_), scores_of


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    moves, meta = raw_segments()
    meta = meta.reset_index(drop=True)
    print(f"bogazici: {meta.user.nunique()} users, {meta.session.nunique()} days, {len(meta)} segments",
          flush=True)

    # Attackers learn from Findlater training users only.
    fx, fl, fmeta = load("findlater")
    f_train = split_users(fmeta.user.unique(), TRAIN_FRACTION, args.seed)
    mask = fmeta.user.isin(f_train).to_numpy()
    neural = train(fx[mask], fl[mask], fmeta.user.to_numpy()[mask], device, args.seed)
    f_raw, f_meta = windows()
    f_meta = f_meta.reset_index(drop=True)
    f_meta["user"] = f_meta["user"].astype(str)
    fcn = train_fcn(diffs(f_raw), f_meta, f_train, device, args.seed)

    x, length, ok = to_sequences(moves)
    z = np.zeros((len(moves), 128), dtype=np.float32)
    z[ok] = embed(neural, x[ok], length[ok], device)
    d = diffs(moves)
    feat_rows = [describe(t, xx, yy) or {} for t, xx, yy in moves]
    feats = pd.DataFrame(feat_rows).assign(user=meta.user, session=meta.session,
                                           session_date=meta.session_date, segment=meta.segment,
                                           kind=meta.kind, session_kind="")
    feats["is_pc"] = (feats.kind == "PC").astype(float)
    feats["is_dd"] = (feats.kind == "DD").astype(float)

    feats, columns = prepare_segments(feats.drop(columns=["kind"]))
    valid = ok & feats[columns].notna().all(axis=1).to_numpy()
    rows = meta[valid]

    attackers = {
        "neural": lambda g: neural_scorer(z, g),
        "fcn": lambda g: (lambda s: (s.users, s))(FcnScorer(fcn, d, g, device)),
        "lda": lambda g: lda_scorer(feats, columns, g),
    }
    records = []
    for protocol, group, gallery_mask, probe_mask in bogazici_protocols(rows):
        gallery = rows[gallery_mask]
        probes = rows[probe_mask].groupby("session").filter(lambda p: len(p) >= 10)
        if probes.empty:
            continue
        for name, make in attackers.items():
            users, scores_of = make(gallery)
            rng = np.random.default_rng(args.seed)
            for repeat in range(REPEATS):
                result = link(scores_of, users, probes[probes.user.isin(set(users))], K, rng)
                records.append(summarize(result, protocol=protocol, group=group, attacker=name,
                                         repeat=repeat, chance=1 / len(users), seed=args.seed))
        print(f"  {protocol} {group}: probes={probes.session.nunique()} "
              + " ".join(f"{r['attacker']}={r['top1']:.2f}" for r in records[-3 * REPEATS::REPEATS]),
              flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(OUT / f"bogazici_seed{args.seed}.csv", index=False)


if __name__ == "__main__":
    main()
