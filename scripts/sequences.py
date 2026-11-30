"""Fixed-length movement sequences for the neural linkage attacker.

Each movement (Findlater trial window, or a free-form segment) is resampled to 60 Hz and
expressed in a movement-aligned, scale-free frame:
  rotate so the start->end direction is +x, divide positions by the start->end distance.
Channels per step: v_along, v_lateral (distances per second), p_along, p_lateral, and the
movement direction (sin, cos) repeated as context. Pixel distances, screen size and the
raw event rate are not inputs.

Sequences are truncated or zero-padded to MAX_STEPS; `length` keeps the true length.

Output: cache/<dataset>/sequences.npz (x: float16 [n, MAX_STEPS, 6], length: int16)
        cache/<dataset>/sequence_meta.parquet (one row per sequence)

Usage: uv run python -I scripts/sequences.py findlater|sapimouse|dfl
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import KEYS, resample, window_end  # noqa: E402
from free_features import SOURCES, load, segments  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HZ = 60
MAX_STEPS = 96
MIN_STEPS = 5
CHANNELS = 6
SEED = 20261009
MAX_PER_SESSION = 400


def encode(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    t, x, y = resample(t, x, y, HZ)
    if len(t) < MIN_STEPS:
        return None
    dx, dy = x[-1] - x[0], y[-1] - y[0]
    distance = float(np.hypot(dx, dy))
    if distance <= 0:
        return None
    c, s = dx / distance, dy / distance
    rel = np.stack([x - x[0], y - y[0]], axis=1) / distance
    along, lateral = rel @ np.array([c, s]), rel @ np.array([-s, c])
    v_along = np.diff(along, prepend=along[0]) * HZ
    v_lateral = np.diff(lateral, prepend=lateral[0]) * HZ
    steps = np.stack([v_along, v_lateral, along, lateral,
                      np.full_like(along, s), np.full_like(along, c)], axis=1)
    return steps[:MAX_STEPS]


def findlater() -> tuple[list[np.ndarray], list[dict]]:
    cache = ROOT / "cache" / "findlater"
    trials = pd.read_parquet(cache / "trials.parquet").set_index(KEYS)
    events = pl.read_parquet(cache / "events.parquet").sort([*KEYS, "t"])
    moves = events.filter(pl.col("event") == "mousemove").group_by(KEYS, maintain_order=True).agg(
        "t", "x", "y")
    last = {e: {tuple(r[:4]): r[4] for r in events.filter(pl.col("event") == e).group_by(KEYS).agg(
        pl.col("t").max()).iter_rows()} for e in ("mousedown", "mouseup")}
    arrays, meta = [], []
    for row in tqdm(moves.iter_rows(), total=moves.height, desc="findlater"):
        key = tuple(row[:4])
        info = trials.loc[key]
        t, x, y = (np.asarray(row[i], dtype=float) for i in (4, 5, 6))
        begin = info["start_area_active_ms"] if pd.notna(info["start_area_active_ms"]) else t[0]
        end = window_end(key[1], last["mousedown"].get(key), last["mouseup"].get(key),
                         float(info["end_ms"]))
        keep = (t >= begin) & (t <= end)
        if keep.sum() < MIN_STEPS:
            continue
        steps = encode(t[keep], x[keep], y[keep])
        if steps is None:
            continue
        arrays.append(steps)
        meta.append(dict(zip(KEYS, key, strict=True)) |
                    {"session": f"{key[0]}/{key[1]}/{key[2]}", "session_date": None})
    return arrays, meta


def free(dataset: str) -> tuple[list[np.ndarray], list[dict]]:
    root, pattern, name_re = SOURCES[dataset]
    rng = np.random.default_rng(SEED)
    arrays, meta = [], []
    for path in tqdm(sorted(root.glob(f"*/{pattern}")), desc=dataset):
        match = name_re.fullmatch(path.name)
        if match is None:
            continue
        try:
            segs = segments(load(path))
        except pl.exceptions.PolarsError:
            continue
        if len(segs) > MAX_PER_SESSION:
            segs = [segs[i] for i in np.sort(rng.choice(len(segs), MAX_PER_SESSION, replace=False))]
        date = dt.date(int(match[1]), int(match[2]), int(match[3]))
        for index, (ts, xs, ys, kind, _hold) in enumerate(segs):
            steps = encode(ts, xs, ys)
            if steps is None:
                continue
            arrays.append(steps)
            meta.append({"user": path.parent.name, "session": f"{path.parent.name}/{path.stem}",
                         "session_date": date, "segment": index, "kind": kind,
                         "session_kind": match[4] if dataset == "sapimouse" else ""})
    return arrays, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["findlater", "sapimouse", "dfl"])
    args = parser.parse_args()
    arrays, meta = findlater() if args.dataset == "findlater" else free(args.dataset)
    x = np.zeros((len(arrays), MAX_STEPS, CHANNELS), dtype=np.float16)
    length = np.zeros(len(arrays), dtype=np.int16)
    for i, steps in enumerate(arrays):
        x[i, : len(steps)] = np.clip(steps, -60, 60)
        length[i] = len(steps)
    out = ROOT / "cache" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "sequences.npz", x=x, length=length)
    frame = pd.DataFrame(meta)
    frame["user"] = frame["user"].astype(str)
    frame.to_parquet(out / "sequence_meta.parquet", index=False)
    print(f"{args.dataset}: sequences={len(frame)} users={frame.user.nunique()} "
          f"median length={int(np.median(length))}")


if __name__ == "__main__":
    main()
