"""Segment free-form mouse logs (SapiMouse, DFL) into movements and extract motor features.

Both datasets use Balabit-style CSVs: client timestamp (ms), button, state, x, y.
A movement segment is a run of Move (or Drag) events that ends at a pause longer than
PAUSE_MS, a button event, or a Move/Drag switch. Segments are kept when they last
MIN_MS-MAX_MS, travel at least MIN_PX in a straight line and have MIN_SAMPLES events.

Each segment is resampled to 60 Hz and described with the same scale-free motor features as
the Findlater trials (features.trial_features), using the segment's own start, end and
straight-line distance in place of the task geometry. Raw pixel distances are not features
(screen size and DPI differ between users); movement direction is kept as sin/cos.

Output: cache/<dataset>/segments.parquet with user, session, session_date, segment index,
segment type (PC = ends in a click, DD = drag, MM = plain move) and features.

Usage: uv run python -I scripts/free_features.py sapimouse|dfl [--max-per-session 400]
"""

import argparse
import datetime as dt
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import resample, trial_features  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAUSE_MS = 300
MIN_MS, MAX_MS = 100, 4000
MIN_PX = 40
MIN_SAMPLES = 5
CLICK_WINDOW_MS = 300
HZ = 60
SEED = 20261009
SOURCES = {
    "sapimouse": (ROOT / "data" / "sapimouse" / "sapimouse", "*.csv",
                  re.compile(r"session_(\d{4})_(\d{2})_(\d{2})_(1min|3min)\.csv")),
    "dfl": (ROOT / "data" / "dfl" / "extracted", "*.CSV",
            re.compile(r"(\d{4})_(\d{2})_(\d{2})__(\d{2}_\d{2}_\d{2})\.CSV")),
}


def load(path: Path) -> pl.DataFrame:
    frame = pl.read_csv(path, has_header=True, new_columns=["t", "button", "state", "x", "y"],
                        schema_overrides={"t": pl.Float64, "x": pl.Float64, "y": pl.Float64},
                        ignore_errors=True, truncate_ragged_lines=True)
    return frame.drop_nulls(["t", "x", "y"]).filter(
        (pl.col("x") < 10000) & (pl.col("y") < 10000) & (pl.col("x") >= 0) & (pl.col("y") >= 0))


def segments(frame: pl.DataFrame) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, str, float]]:
    t = frame["t"].to_numpy()
    x = frame["x"].to_numpy()
    y = frame["y"].to_numpy()
    state = frame["state"].to_numpy()
    moving = np.isin(state, ["Move", "Drag"])
    press_times = t[state == "Pressed"]
    release_times = t[state == "Released"]
    out = []
    begin = None
    for i in range(len(t) + 1):
        breaks = (i == len(t) or not moving[i] or
                  (begin is not None and (t[i] - t[i - 1] > PAUSE_MS or state[i] != state[begin])))
        if begin is not None and breaks:
            end = i
            if end - begin >= MIN_SAMPLES:
                ts, xs, ys = t[begin:end], x[begin:end], y[begin:end]
                duration = ts[-1] - ts[0]
                distance = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))
                if MIN_MS <= duration <= MAX_MS and distance >= MIN_PX:
                    kind, hold = ("DD", np.nan) if state[begin] == "Drag" else ("MM", np.nan)
                    if kind == "MM":
                        nxt = press_times[(press_times >= ts[-1]) & (press_times <= ts[-1] + CLICK_WINDOW_MS)]
                        if len(nxt):
                            rel = release_times[release_times >= nxt[0]]
                            kind, hold = "PC", float(rel[0] - nxt[0]) if len(rel) else np.nan
                    out.append((ts, xs, ys, kind, hold))
            begin = None
        if i < len(t) and moving[i] and begin is None:
            begin = i
    return out


def describe(ts: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> dict[str, float] | None:
    tr, xr, yr = resample(ts, xs, ys, HZ)
    if len(tr) < MIN_SAMPLES:
        return None
    start, goal = np.array([xr[0], yr[0]]), np.array([xr[-1], yr[-1]])
    distance = float(np.linalg.norm(goal - start))
    feats = trial_features(tr, xr, yr, start, goal, distance)
    if feats is None:
        return None
    angle = np.arctan2(goal[1] - start[1], goal[0] - start[0])
    return feats | {"dir_sin": float(np.sin(angle)), "dir_cos": float(np.cos(angle))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=sorted(SOURCES))
    parser.add_argument("--max-per-session", type=int, default=400)
    args = parser.parse_args()
    root, pattern, name_re = SOURCES[args.dataset]
    rng = np.random.default_rng(SEED)
    rows = []
    files = sorted(root.glob(f"*/{pattern}"))
    for path in tqdm(files, desc=args.dataset):
        match = name_re.fullmatch(path.name)
        if match is None:
            continue
        user = path.parent.name
        date = dt.date(int(match[1]), int(match[2]), int(match[3]))
        session = f"{user}/{path.stem}"
        try:
            segs = segments(load(path))
        except pl.exceptions.PolarsError as error:
            print(f"skipped unreadable file {path}: {error}", file=sys.stderr)
            continue
        if len(segs) > args.max_per_session:
            keep = np.sort(rng.choice(len(segs), size=args.max_per_session, replace=False))
            segs = [segs[i] for i in keep]
        for index, (ts, xs, ys, kind, hold) in enumerate(segs):
            feats = describe(ts, xs, ys)
            if feats is None:
                continue
            rows.append({"user": user, "session": session, "session_date": date,
                         "session_kind": match[4] if args.dataset == "sapimouse" else "",
                         "segment": index, "kind": kind, "click_hold_ms": hold,
                         "is_pc": float(kind == "PC"), "is_dd": float(kind == "DD")} | feats)
    out = ROOT / "cache" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_parquet(out / "segments.parquet", index=False)
    print(f"{args.dataset}: users={frame.user.nunique()} sessions={frame.session.nunique()} "
          f"segments={len(frame)}")
    print(frame.groupby("kind").size().to_dict())


if __name__ == "__main__":
    main()
