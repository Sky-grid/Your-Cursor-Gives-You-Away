"""Only the deterministic transforms for the utility audit."""

import numpy as np

Movement = tuple[np.ndarray, np.ndarray, np.ndarray]


def downsample(
    t: np.ndarray, x: np.ndarray, y: np.ndarray, hz: float, rng: np.random.Generator
) -> Movement:
    del rng
    grid = np.arange(t[0], t[-1] + 1e-9, 1000.0 / hz)
    if grid[-1] < t[-1]:
        grid = np.append(grid, t[-1])
    return grid, np.interp(grid, t, x), np.interp(grid, t, y)


def minimum_jerk(
    t: np.ndarray, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    duration = t[-1] - t[0]
    tau = (t - t[0]) / duration if duration > 0 else np.zeros_like(t)
    shape = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    return x[0] + (x[-1] - x[0]) * shape, y[0] + (y[-1] - y[0]) * shape


def canonical_events(
    t: np.ndarray, x: np.ndarray, y: np.ndarray, alpha: float, rng: np.random.Generator
) -> Movement:
    """Canonicalize positions but keep the original event timestamps.

    Kept to document a leak: event-driven logs only fire while the mouse moves, so the
    timestamps alone reveal when the user moved and paused.
    """
    del rng
    mx, my = minimum_jerk(t, x, y)
    return t, (1 - alpha) * x + alpha * mx, (1 - alpha) * y + alpha * my


def canonical(
    t: np.ndarray, x: np.ndarray, y: np.ndarray, alpha: float, rng: np.random.Generator
) -> Movement:
    """Canonicalize on a uniform 60 Hz clock, discarding the original event timestamps."""
    del rng
    grid = np.arange(t[0], t[-1] + 1e-9, 1000.0 / 60)
    if grid[-1] < t[-1]:
        grid = np.append(grid, t[-1])
    gx, gy = np.interp(grid, t, x), np.interp(grid, t, y)
    mx, my = minimum_jerk(grid, gx, gy)
    return grid, (1 - alpha) * gx + alpha * mx, (1 - alpha) * gy + alpha * my


def canonical_dst(
    t: np.ndarray, x: np.ndarray, y: np.ndarray, terms: float, rng: np.random.Generator
) -> Movement:
    """Canonicalization that keeps only the low-frequency part of the personal residual.

    On a uniform 60 Hz clock, the residual r = trajectory - minimum-jerk trajectory is zero at
    both ends, so it is projected onto the first `terms` sine functions sin(k pi tau),
    k = 1..terms (tau = normalised time). Only that projection is added back. Higher
    frequencies (submovements, tremor, fine timing) are discarded, so the map is not
    invertible; terms = 0 equals canonical(alpha = 1). Start, end and duration are kept.
    """
    del rng
    grid, gx, gy = canonical(t, x, y, 0.0, np.random.default_rng(0))  # 60 Hz clock only
    mx, my = minimum_jerk(grid, gx, gy)
    k = int(terms)
    duration = grid[-1] - grid[0]
    if k <= 0 or duration <= 0 or len(grid) < k + 2:
        return grid, mx, my
    tau = (grid - grid[0]) / duration
    basis = np.sin(np.pi * np.outer(tau, np.arange(1, k + 1)))
    residual = np.stack([gx - mx, gy - my], axis=1)
    coef, *_ = np.linalg.lstsq(basis, residual, rcond=None)
    smooth_residual = basis @ coef
    return grid, mx + smooth_residual[:, 0], my + smooth_residual[:, 1]


def respace_runs(t: np.ndarray, tau: float) -> np.ndarray:
    """Event times with every run of intervals <= tau ms spread evenly between its end events.

    Intervals > tau (pauses), the first and the last time are kept exactly. Duplicate
    timestamps are intervals of 0 and so part of a run. Assumes t is non-decreasing.
    """
    t = np.asarray(t, dtype=float)
    if len(t) < 3:  # no event lies inside a run
        return t.copy()
    pause = np.diff(t) > tau
    anchor = np.zeros(len(t), dtype=bool)
    anchor[[0, -1]] = True
    anchor[:-1] |= pause  # last event before a pause
    anchor[1:] |= pause  # first event after a pause
    index = np.flatnonzero(anchor)
    return np.interp(np.arange(len(t)), index, t[index])


def canonical_events_pauses(
    t: np.ndarray, x: np.ndarray, y: np.ndarray, tau: float, rng: np.random.Generator
) -> Movement:
    """canonical_events (alpha = 1) after re-spacing the events inside runs (respace_runs).

    The minimum-jerk position is a function of normalised time with the same start, end and
    duration, so it is evaluated at the re-spaced times. Fewer than 3 events: canonical_events.
    """
    return canonical_events(respace_runs(t, tau), x, y, 1.0, rng)
