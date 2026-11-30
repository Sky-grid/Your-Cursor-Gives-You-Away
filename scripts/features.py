"""Per-trial movement features for the baseline linkage attack (phase 0).

Two groups:
  motor   scale-free kinematics. Distances are divided by the trial amplitude (px), times are
          in ms or normalised by movement time, so they do not encode screen size directly.
  device  screen size and the median event interval: a device fingerprint, not a motor
          signature. They are kept separate so that the attack can be run with and without them.

Movement window: mousemove events from startAreaActive (or trial start) to the task's end
event (see window_end).

Event-driven logs arrive every 4-17 ms depending on the device, and sample-based features
(submovement count, deceleration, angle histogram) pick that up. `--resample-hz 60` linearly
interpolates each window onto a fixed grid first, so the motor features no longer encode the
event rate.

Usage: uv run python -I scripts/features.py [--resample-hz 60]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "findlater"
PROFILE_BINS = 10
ANGLE_BINS = 8
MIN_SAMPLES = 5
ONSET_PX = 2.0
KEYS = ["user", "task", "block", "trial"]


def smooth(values: np.ndarray, width: int = 3) -> np.ndarray:
    if len(values) < width:
        return values
    kernel = np.ones(width) / width
    return np.convolve(values, kernel, mode="same")


def trial_features(t: np.ndarray, x: np.ndarray, y: np.ndarray, start: np.ndarray,
                   goal: np.ndarray, amplitude: float) -> dict[str, float] | None:
    moved = np.hypot(x - x[0], y - y[0]) > ONSET_PX
    if not moved.any():
        return None
    onset = int(np.argmax(moved))
    t, x, y = t[onset:], x[onset:], y[onset:]
    if len(t) < MIN_SAMPLES or t[-1] <= t[0]:
        return None
    mt = float(t[-1] - t[0])
    dt = np.diff(t).astype(float)
    dt[dt <= 0] = np.nan
    step = np.hypot(np.diff(x), np.diff(y))
    speed = np.nan_to_num(step / dt) / amplitude * 1000.0  # amplitudes per second
    speed_s = smooth(speed)
    peak = float(np.nanmax(speed_s)) if len(speed_s) else 0.0
    if peak <= 0:
        return None
    tau = (t[1:] - t[0]) / mt
    # Normalised speed profile on a fixed time grid.
    grid = (np.arange(PROFILE_BINS) + 0.5) / PROFILE_BINS
    profile = np.interp(grid, tau, speed_s / peak)
    # Submovements: local maxima of the smoothed speed above 10% of the peak.
    inner = speed_s[1:-1]
    peaks = np.sum((inner > speed_s[:-2]) & (inner >= speed_s[2:]) & (inner > 0.1 * peak))
    # Axis-aligned progress and lateral deviation.
    axis = goal - start
    norm = np.linalg.norm(axis)
    unit = axis / norm if norm > 0 else np.array([1.0, 0.0])
    rel = np.stack([x - start[0], y - start[1]], axis=1)
    along = rel @ unit / amplitude
    lateral = (rel @ np.array([-unit[1], unit[0]])) / amplitude
    # Direction changes (CCS 2011 style angle features).
    heading = np.arctan2(np.diff(y), np.diff(x))
    valid = step > 0
    turn = np.abs(np.angle(np.exp(1j * np.diff(heading[valid])))) if valid.sum() > 1 else np.zeros(1)
    hist, _ = np.histogram(turn, bins=ANGLE_BINS, range=(0, np.pi))
    hist = hist / max(hist.sum(), 1)
    accel = np.diff(speed_s) / (dt[1:] / 1000.0) if len(speed_s) > 1 else np.zeros(1)
    accel = np.nan_to_num(accel)
    late = t[1:] >= t[-1] - 200
    straight = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))
    feats = {
        "mt_ms": mt,
        "log_mt": np.log(mt),
        "path_eff": straight / max(step.sum(), 1e-9),
        "peak_speed": peak,
        "mean_speed": float(np.nanmean(speed)),
        "t_peak": float(tau[int(np.nanargmax(speed_s))]),
        "n_submoves": float(peaks),
        "max_lateral": float(np.max(np.abs(lateral))),
        "mean_lateral": float(np.mean(lateral)),
        "overshoot": float(max(along.max() - 1.0, 0.0)),
        "end_speed_sd": float(np.nanstd(speed[late])) if late.any() else 0.0,
        "peak_accel": float(accel.max()) / peak,
        "peak_decel": float(-accel.min()) / peak,
        "pause_frac": float(np.mean(step == 0)),
        "turn_mean": float(turn.mean()),
    }
    feats |= {f"prof_{i}": float(v) for i, v in enumerate(profile)}
    feats |= {f"angle_{i}": float(v) for i, v in enumerate(hist)}
    return feats


def window_end(task: str, last_down: float | None, last_up: float | None, trial_end: float) -> float:
    """End of the movement window by task.

    Pointing ends at the selecting mousedown, Dragging and Steering at the final release,
    Crossing (no button) at the trial end.
    """
    if task == "Pointing" and last_down is not None:
        return last_down
    if task in {"Dragging", "Steering"} and last_up is not None:
        return last_up
    return trial_end


def resample(t: np.ndarray, x: np.ndarray, y: np.ndarray, hz: float
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear interpolation onto a fixed grid; duplicate timestamps keep the last sample."""
    t, index = np.unique(t[::-1], return_index=True)
    x, y = x[::-1][index], y[::-1][index]
    grid = np.arange(t[0], t[-1] + 1e-9, 1000.0 / hz)
    return grid, np.interp(grid, t, x), np.interp(grid, t, y)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resample-hz", type=float, default=None)
    args = parser.parse_args()
    trials = pd.read_parquet(CACHE / "trials.parquet")
    events = pl.read_parquet(CACHE / "events.parquet").sort([*KEYS, "t"])
    moves = events.filter(pl.col("event") == "mousemove")
    downs = events.filter(pl.col("event") == "mousedown").group_by(KEYS).agg(
        pl.col("t").max().alias("last_down"))
    ups = events.filter(pl.col("event") == "mouseup").group_by(KEYS).agg(
        pl.col("t").max().alias("last_up"))
    intervals = moves.with_columns(pl.col("t").diff().over(KEYS).alias("dt")).group_by("user").agg(
        pl.col("dt").drop_nulls().median().alias("median_dt"))
    grouped = moves.group_by(KEYS, maintain_order=True).agg("t", "x", "y")
    info = trials.set_index(KEYS)
    down_at = {tuple(r[:4]): r[4] for r in downs.iter_rows()}
    up_at = {tuple(r[:4]): r[4] for r in ups.iter_rows()}
    rows = []
    for row in tqdm(grouped.iter_rows(), total=grouped.height, desc="trials"):
        key = tuple(row[:4])
        meta = info.loc[key]
        t = np.asarray(row[4], dtype=float)
        x = np.asarray(row[5], dtype=float)
        y = np.asarray(row[6], dtype=float)
        begin = meta["start_area_active_ms"] if pd.notna(meta["start_area_active_ms"]) else t[0]
        end = window_end(key[1], down_at.get(key), up_at.get(key), float(meta["end_ms"]))
        keep = (t >= begin) & (t <= end)
        if keep.sum() < MIN_SAMPLES or not meta["amplitude"]:
            continue
        start = np.array([meta["start_x"], meta["start_y"]], dtype=float)
        goal = np.array([meta["target_x"], meta["target_y"]], dtype=float)
        if np.isnan(start).any() or np.isnan(goal).any():
            start, goal = np.array([x[keep][0], y[keep][0]]), np.array([x[keep][-1], y[keep][-1]])
        tw, xw, yw = t[keep], x[keep], y[keep]
        if args.resample_hz:
            tw, xw, yw = resample(tw, xw, yw, args.resample_hz)
            if len(tw) < MIN_SAMPLES:
                continue
        feats = trial_features(tw, xw, yw, start, goal, float(meta["amplitude"]))
        if feats is None:
            continue
        down = down_at.get(key)
        up = up_at.get(key)
        feats["click_hold_ms"] = float(up - down) if down and up and up >= down else np.nan
        feats["pre_click_pause_ms"] = float(down - t[keep][-1]) if down else np.nan
        rows.append(dict(zip(KEYS, key, strict=True)) | feats)
    frame = pd.DataFrame(rows)
    frame = frame.merge(trials[[*KEYS, "screen_w", "screen_h", "width", "amplitude", "success"]],
                        on=KEYS).merge(intervals.to_pandas(), on="user")
    name = f"features_r{int(args.resample_hz)}.parquet" if args.resample_hz else "features.parquet"
    frame.to_parquet(CACHE / name, index=False)
    print(f"feature rows={len(frame)} users={frame.user.nunique()} of trials={len(trials)}")


if __name__ == "__main__":
    main()
