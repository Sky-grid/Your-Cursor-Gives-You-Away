"""Feature definitions used for the paired utility audit."""

import numpy as np

PROFILE_BINS = 10
ANGLE_BINS = 8
MIN_SAMPLES = 5
ONSET_PX = 2.0


def smooth(values: np.ndarray, width: int = 3) -> np.ndarray:
    if len(values) < width:
        return values
    kernel = np.ones(width) / width
    return np.convolve(values, kernel, mode="same")


def trial_features(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    start: np.ndarray,
    goal: np.ndarray,
    amplitude: float,
) -> dict[str, float] | None:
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
    peaks = np.sum(
        (inner > speed_s[:-2]) & (inner >= speed_s[2:]) & (inner > 0.1 * peak)
    )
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
    turn = (
        np.abs(np.angle(np.exp(1j * np.diff(heading[valid]))))
        if valid.sum() > 1
        else np.zeros(1)
    )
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


def window_end(
    task: str, last_down: float | None, last_up: float | None, trial_end: float
) -> float:
    """End of the movement window by task.

    Pointing ends at the selecting mousedown, Dragging and Steering at the final release,
    Crossing (no button) at the trial end.
    """
    if task == "Pointing" and last_down is not None:
        return last_down
    if task in {"Dragging", "Steering"} and last_up is not None:
        return last_up
    return trial_end


def resample(
    t: np.ndarray, x: np.ndarray, y: np.ndarray, hz: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear interpolation onto a fixed grid; duplicate timestamps keep the last sample."""
    t, index = np.unique(t[::-1], return_index=True)
    x, y = x[::-1][index], y[::-1][index]
    grid = np.arange(t[0], t[-1] + 1e-9, 1000.0 / hz)
    return grid, np.interp(grid, t, x), np.interp(grid, t, y)
