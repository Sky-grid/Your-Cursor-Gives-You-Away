"""Long-term linkage and defenses on the Buffalo (UB) mouse-and-events dataset.

Data (logs in data/buffalo/ or $BUFFALO_DIR): 148 users, three sessions about 4 weeks apart (median gaps 28 and 28 days). Each session
has two log files with "Mouse Coordinates" (x, y) and click events, timestamps in .NET ticks
(100 ns). Only coordinates, clicks and timestamps are read; window titles, computer and user
names and IP addresses in the logs are ignored. The file name is UUU + session + keyboard code +
part; 75 users keep keyboard code 0 in all sessions, 73 switch keyboards between sessions.

Segments: free_features.segments (pause > 300 ms or click, 100-4000 ms, >= 40 px), at most
PER_SESSION random segments per session (seeded), cached.

Attackers (trained on Findlater training users only; Buffalo is unseen):
  neural  our encoder (60 Hz sequences, CosFace)
  fcn     SapiMouse FCN (raw |dx|,|dy| event blocks; releases sparser than 60 Hz are first
          interpolated to 60 Hz, as an adaptive attacker would)
  lda     shrinkage LDA on the 60 Hz motor features, fitted on the Buffalo gallery
For a defense, every attacker is adaptive: neural and FCN are re-trained on anonymized Findlater
training users, LDA is fitted on the anonymized gallery. Gallery and probes are anonymized.

Protocols (all 148 users enrolled; chance 1/148). A probe is a chunk of K consecutive segments of
the probe session, so each session gives several probes.
  s1->s2   enrol on session 1, probe session 2 (about 4 weeks later)
  s1->s3   enrol on session 1, probe session 3 (about 8 weeks later)
  s12->s3  enrol on sessions 1 and 2, probe session 3
Results are reported for all users and split by keyboard condition (same / switched).

Usage: uv run python -I scripts/buffalo.py --seed N [--defenses none:0 canonical:1 ...] [--tag T]
"""

import argparse
import os
import pickle
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from adaptive_strong import for_fcn  # noqa: E402
from anonymize import apply  # noqa: E402
from bogazici import lda_scorer  # noqa: E402
from free_features import describe, segments  # noqa: E402
from linkage_free import prepare as prepare_segments  # noqa: E402
from metric_attack import TRAIN_FRACTION, embed, link, neural_scorer, split_users, summarize, train  # noqa: E402
from prior_attackers import FcnScorer, diffs, train_fcn  # noqa: E402
from privacy_utility import to_sequences, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(os.environ.get("BUFFALO_DIR", ROOT / "data" / "buffalo"))  # the *.txt logs (not redistributed; see README)
CACHE = ROOT / "cache" / "buffalo"
OUT = ROOT / "results" / "phase7"
PER_SESSION, K, REPEATS, SEED_SEGMENTS = 400, 25, 3, 20261013
LINE = re.compile(r"^(\d{15,})\s*\|[^|]*\|\s*(Mouse Coordinates|Left|Right)\s*\|\s*([^|]*)$")
TICKS_PER_MS = 10_000
DOTNET_EPOCH_US = 62_135_596_800 * 10**6


def read_log(path: Path) -> pd.DataFrame:
    """Coordinates and clicks of one log file as (t ms, x, y, state); payloads of other events are skipped."""
    rows = []
    last_xy = None
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = LINE.match(line.strip())
            if not m:
                continue
            tick, kind, payload = int(m.group(1)), m.group(2), m.group(3).strip()
            if kind == "Mouse Coordinates":
                parts = payload.split(",")
                if len(parts) != 2:
                    continue
                last_xy = (float(parts[0]), float(parts[1]))
                rows.append((tick, last_xy[0], last_xy[1], "Move"))
            elif last_xy is not None:  # a click: press and release at the last cursor position
                rows.append((tick, last_xy[0], last_xy[1], "Pressed"))
                rows.append((tick, last_xy[0], last_xy[1], "Released"))
    frame = pd.DataFrame(rows, columns=["tick", "x", "y", "state"])
    frame["t"] = (frame.tick - frame.tick.iloc[0]) / TICKS_PER_MS if len(frame) else []
    return frame


def raw_segments() -> tuple[list, pd.DataFrame]:
    path = CACHE / "raw_segments.pkl"
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)  # noqa: S301 -- produced by this script
    rng = np.random.default_rng(SEED_SEGMENTS)
    files = sorted(SRC.glob("*.txt"))
    groups: dict[tuple[str, int], list[Path]] = {}
    for f in files:
        groups.setdefault((f.stem[:3], int(f.stem[3])), []).append(f)
    moves, meta = [], []
    for (user, session), parts in tqdm(sorted(groups.items()), desc="buffalo sessions"):
        segs, first_tick = [], None
        for part in sorted(parts):
            frame = read_log(part)
            if frame.empty:
                continue
            first_tick = frame.tick.iloc[0] if first_tick is None else min(first_tick, frame.tick.iloc[0])
            pf = pl.from_pandas(frame[["t", "x", "y", "state"]])
            segs += [(s, part.stem) for s in segments(pf)]
        if len(segs) > PER_SESSION:
            segs = [segs[i] for i in np.sort(rng.choice(len(segs), PER_SESSION, replace=False))]
        date = pd.Timestamp(int(first_tick) // 10 - DOTNET_EPOCH_US, unit="us").date()
        keyboard = int(parts[0].stem[4])
        for index, ((t, x, y, kind, _hold), part) in enumerate(segs):
            t, first = np.unique(t, return_index=True)
            if len(t) < 5:
                continue
            moves.append((t, x[first], y[first]))
            meta.append({"user": f"B{user}", "session": f"B{user}/s{session + 1}", "session_idx": session + 1,
                         "session_date": date, "keyboard": keyboard, "part": part[-1], "segment": index,
                         "kind": kind})
    frame = pd.DataFrame(meta)
    switched = frame.groupby("user").keyboard.transform("nunique") > 1
    frame["kb_group"] = np.where(switched, "switched", "same")
    CACHE.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump((moves, frame), f)
    return moves, frame


def probe_chunks(rows: pd.DataFrame) -> pd.Series:
    """Probe unit: consecutive chunks of K segments within each session."""
    order = rows.groupby("session").cumcount()
    return rows.session + "#" + (order // K).astype(str)


PROTOCOLS = [("s1->s2", [1], 2), ("s1->s3", [1], 3), ("s12->s3", [1, 2], 3)]


def features(moves: list, meta: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    rows = [describe(t, x, y) or {} for t, x, y in moves]
    feats = pd.DataFrame(rows).assign(user=meta.user, session=meta.session, session_date=meta.session_date,
                                      segment=meta.segment, kind=meta.kind, session_kind="")
    feats["is_pc"] = (feats.kind == "PC").astype(float)
    feats["is_dd"] = (feats.kind == "DD").astype(float)
    return prepare_segments(feats.drop(columns=["kind"]))


def run_condition(method: str, strength: float, seed: int, device: str, fl_raw: list, fl_meta: pd.DataFrame,
                  train_users: set, b_raw: list, b_meta: pd.DataFrame) -> list[dict]:
    rng = np.random.default_rng(seed)
    if method == "none":
        fl_moves, b_moves = fl_raw, b_raw
    else:
        fl_moves = [apply(method, strength, t, x, y, rng) for t, x, y in fl_raw]
        b_moves = [apply(method, strength, t, x, y, rng) for t, x, y in b_raw]
    # attackers learn from (anonymized) Findlater training users
    fx, fl, fok = to_sequences(fl_moves)
    mask = fl_meta.user.isin(train_users).to_numpy() & fok
    neural = train(fx[mask], fl[mask], fl_meta.user.to_numpy()[mask], device, seed)
    fcn = train_fcn(diffs(for_fcn(fl_moves)), fl_meta, train_users, device, seed)

    x, length, ok = to_sequences(b_moves)
    z = np.zeros((len(b_moves), 128), dtype=np.float32)
    z[ok] = embed(neural, x[ok], length[ok], device)
    d = diffs(for_fcn(b_moves))
    feats, columns = features(b_moves, b_meta)
    valid = ok & feats[columns].notna().all(axis=1).to_numpy()
    rows = b_meta[valid].copy()
    attackers = {
        "neural": lambda g: neural_scorer(z, g),
        "fcn": lambda g: (lambda s: (s.users, s))(FcnScorer(fcn, d, g, device)),
        "lda": lambda g: lda_scorer(feats, columns, g),
    }
    records = []
    for protocol, enrol, probe_idx in PROTOCOLS:
        gallery = rows[rows.session_idx.isin(enrol)]
        probes = rows[rows.session_idx == probe_idx].copy()
        probes["session"] = probe_chunks(probes)
        probes = probes.groupby("session").filter(lambda p: len(p) >= K)
        for name, make in attackers.items():
            users, scores_of = make(gallery)
            run_rng = np.random.default_rng(seed)
            for repeat in range(REPEATS):
                result = link(scores_of, users, probes[probes.user.isin(set(users))], K, run_rng)
                result["kb_group"] = result.user.map(rows.groupby("user").kb_group.first())
                for group, part in [("all", result), *result.groupby("kb_group")]:
                    records.append(summarize(part, protocol=protocol, group=group, attacker=name,
                                             method=method, strength=strength, repeat=repeat,
                                             chance=1 / len(users), seed=seed))
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--defenses", nargs="+", default=["none:0"])
    parser.add_argument("--tag", default="raw")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    b_raw, b_meta = raw_segments()
    b_meta = b_meta.reset_index(drop=True)
    print(f"buffalo: {b_meta.user.nunique()} users, {b_meta.session.nunique()} sessions, {len(b_meta)} segments; "
          f"keyboard groups {b_meta.groupby('kb_group').user.nunique().to_dict()}", flush=True)
    fl_raw, fl_meta = windows()
    fl_meta = fl_meta.reset_index(drop=True)
    fl_meta["user"] = fl_meta["user"].astype(str)
    train_users = split_users(fl_meta.user.unique(), TRAIN_FRACTION, args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for spec in args.defenses:
        method, strength = spec.split(":")
        started = time.time()
        records += run_condition(method, float(strength), args.seed, device, fl_raw, fl_meta, train_users,
                                 b_raw, b_meta)
        frame = pd.DataFrame(records)
        frame.to_csv(OUT / f"buffalo_{args.tag}_seed{args.seed}.csv", index=False)
        view = frame[(frame.method == method) & (frame.group == "all")].groupby(
            ["attacker", "protocol"]).top1.mean().unstack("protocol")
        print(f"== {method} {strength} seed {args.seed} ({(time.time() - started) / 60:.1f} min)\n"
              f"{view.round(3)}", flush=True)


if __name__ == "__main__":
    main()
