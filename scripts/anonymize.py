"""Trajectory anonymizers: four baselines and motor canonicalization.

Each function maps one movement (t ms, x px, y px; event-driven) to an anonymized movement
and keeps the start time. `strength` is the method's single knob; the levels used in the
experiments are in LEVELS.

Baselines
  gauss       i.i.d. Gaussian noise on x, y (sigma in px)
  jitter      Gaussian noise on timestamps (sigma in ms), re-sorted to stay monotonic
              (timing obfuscation in the spirit of Kloak / Monaco & Tappert)
  downsample  keep one sample per 1000/strength ms and interpolate linearly
              (compression / reduced timer precision)
  smooth      moving average over a window of `strength` ms

Proposed
  canonical   motor canonicalization: resample onto a uniform 60 Hz clock, then blend the
              movement with the minimum-jerk trajectory that has the same start point,
              end point and duration (canonical_events keeps the original event times;
              it leaks timing and is reported only to document that leak).
  canonical_dst  non-invertible knob: keep only the first K sine components of the
              personal residual (trajectory minus minimum-jerk); K = 0 is canonical(1).
              x' = (1 - a) x + a x_mj, with a = strength in [0, 1].
              Keeps where and when the movement starts and ends, removes the user's
              velocity-profile shape, curvature and submovements (at a = 1).

Controls for the timestamp side channel (2026-11-30)
  canonical_events_pauses  canonical_events (alpha = 1) on re-written event times: inside each
              run of consecutive intervals <= tau ms (tau = strength; 50 ms used) the events are
              re-spaced evenly between the run's first and last event; every interval > tau
              (a pause) is kept exactly. Duration and pause pattern stay, the per-event reporting
              rhythm goes, so it separates "when the hand stopped" from the device report rate.
              The number of events per run (hence the mean rate within a run) is kept.
              Not in LEVELS: privacy_utility.py runs every LEVELS key by default.
"""

from collections.abc import Callable

import numpy as np

Movement = tuple[np.ndarray, np.ndarray, np.ndarray]

LEVELS: dict[str, list[float]] = {
    "gauss": [2, 4, 8, 16],
    "jitter": [5, 10, 20, 40],
    "downsample": [30, 15, 8, 4],
    "smooth": [50, 100, 200, 400],
    "canonical": [0.25, 0.5, 0.75, 1.0],
    "canonical_events": [0.25, 0.5, 0.75, 1.0],
    "canonical_dst": [6, 4, 2, 1],  # sine terms kept; fewer = stronger
    # Priority 3 (2026-10-11)
    "downsample_low": [2, 1],       # downsampling below 4 Hz
    "uniform_clock": [60],          # positions untouched, original event times replaced
    "combo": [1, 2, 3, 4],          # index into COMBOS: canonical_dst K, then downsample Hz
    # Attribute-inference defenses (2026-10-13): blur movement duration, which carries the
    # motor-impairment signal, alone and on top of the default defense (downsample 4 Hz)
    "time_warp": [0.1, 0.2, 0.4],          # duration scaled by exp(N(0, sigma))
    "duration_quant": [100, 250, 500],     # duration rounded up to a multiple of q ms
    "ds4_time_warp": [0.1, 0.2, 0.4],
    "ds4_duration_quant": [100, 250, 500],
}
COMBOS: dict[int, tuple[int, float]] = {1: (4, 8.0), 2: (2, 8.0), 3: (4, 4.0), 4: (2, 4.0)}


def gauss(t: np.ndarray, x: np.ndarray, y: np.ndarray, sigma: float,
          rng: np.random.Generator) -> Movement:
    return t, x + rng.normal(0, sigma, len(x)), y + rng.normal(0, sigma, len(y))


def jitter(t: np.ndarray, x: np.ndarray, y: np.ndarray, sigma: float,
           rng: np.random.Generator) -> Movement:
    shifted = t + rng.normal(0, sigma, len(t))
    shifted[0] = t[0]
    order = np.argsort(shifted, kind="stable")
    return shifted[order], x, y  # positions keep their order; only their times move


def downsample(t: np.ndarray, x: np.ndarray, y: np.ndarray, hz: float,
               rng: np.random.Generator) -> Movement:
    del rng
    grid = np.arange(t[0], t[-1] + 1e-9, 1000.0 / hz)
    if grid[-1] < t[-1]:
        grid = np.append(grid, t[-1])
    return grid, np.interp(grid, t, x), np.interp(grid, t, y)


def smooth(t: np.ndarray, x: np.ndarray, y: np.ndarray, window_ms: float,
           rng: np.random.Generator) -> Movement:
    del rng
    out_x, out_y = np.empty_like(x), np.empty_like(y)
    left = np.searchsorted(t, t - window_ms / 2, side="left")
    right = np.searchsorted(t, t + window_ms / 2, side="right")
    cx, cy = np.concatenate([[0], np.cumsum(x)]), np.concatenate([[0], np.cumsum(y)])
    out_x[:] = (cx[right] - cx[left]) / (right - left)
    out_y[:] = (cy[right] - cy[left]) / (right - left)
    return t, out_x, out_y


def minimum_jerk(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    duration = t[-1] - t[0]
    tau = (t - t[0]) / duration if duration > 0 else np.zeros_like(t)
    shape = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    return x[0] + (x[-1] - x[0]) * shape, y[0] + (y[-1] - y[0]) * shape


def canonical_events(t: np.ndarray, x: np.ndarray, y: np.ndarray, alpha: float,
                     rng: np.random.Generator) -> Movement:
    """Canonicalize positions but keep the original event timestamps.

    Kept to document a leak: event-driven logs only fire while the mouse moves, so the
    timestamps alone reveal when the user moved and paused.
    """
    del rng
    mx, my = minimum_jerk(t, x, y)
    return t, (1 - alpha) * x + alpha * mx, (1 - alpha) * y + alpha * my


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
    anchor[1:] |= pause   # first event after a pause
    index = np.flatnonzero(anchor)
    return np.interp(np.arange(len(t)), index, t[index])


def canonical_events_pauses(t: np.ndarray, x: np.ndarray, y: np.ndarray, tau: float,
                            rng: np.random.Generator) -> Movement:
    """canonical_events (alpha = 1) after re-spacing the events inside runs (respace_runs).

    The minimum-jerk position is a function of normalised time with the same start, end and
    duration, so it is evaluated at the re-spaced times. Fewer than 3 events: canonical_events.
    """
    return canonical_events(respace_runs(t, tau), x, y, 1.0, rng)


def canonical(t: np.ndarray, x: np.ndarray, y: np.ndarray, alpha: float,
              rng: np.random.Generator) -> Movement:
    """Canonicalize on a uniform 60 Hz clock, discarding the original event timestamps."""
    del rng
    grid = np.arange(t[0], t[-1] + 1e-9, 1000.0 / 60)
    if grid[-1] < t[-1]:
        grid = np.append(grid, t[-1])
    gx, gy = np.interp(grid, t, x), np.interp(grid, t, y)
    mx, my = minimum_jerk(grid, gx, gy)
    return grid, (1 - alpha) * gx + alpha * mx, (1 - alpha) * gy + alpha * my


def canonical_dst(t: np.ndarray, x: np.ndarray, y: np.ndarray, terms: float,
                  rng: np.random.Generator) -> Movement:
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


def uniform_clock(t: np.ndarray, x: np.ndarray, y: np.ndarray, hz: float,
                  rng: np.random.Generator) -> Movement:
    """Control: keep the positions, replace the event timestamps by a uniform clock."""
    del rng
    grid = np.arange(t[0], t[-1] + 1e-9, 1000.0 / hz)
    if grid[-1] < t[-1]:
        grid = np.append(grid, t[-1])
    return grid, np.interp(grid, t, x), np.interp(grid, t, y)


def combo(t: np.ndarray, x: np.ndarray, y: np.ndarray, index: float,
          rng: np.random.Generator) -> Movement:
    """Canonicalization keeping K sine terms, then downsampling (COMBOS[index] = (K, Hz))."""
    terms, hz = COMBOS[int(index)]
    gt, gx, gy = canonical_dst(t, x, y, terms, rng)
    return downsample(gt, gx, gy, hz, rng)


def time_warp(t: np.ndarray, x: np.ndarray, y: np.ndarray, sigma: float,
              rng: np.random.Generator) -> Movement:
    """Scale the movement's duration by exp(N(0, sigma)); positions and their order are kept."""
    return t[0] + (t - t[0]) * float(np.exp(rng.normal(0, sigma))), x, y


def duration_quant(t: np.ndarray, x: np.ndarray, y: np.ndarray, q: float,
                   rng: np.random.Generator) -> Movement:
    """Stretch the movement so that its duration is rounded up to a multiple of q ms."""
    del rng
    duration = t[-1] - t[0]
    if duration <= 0:
        return t, x, y
    return t[0] + (t - t[0]) * (np.ceil(duration / q) * q / duration), x, y


def ds4_time_warp(t: np.ndarray, x: np.ndarray, y: np.ndarray, sigma: float,
                  rng: np.random.Generator) -> Movement:
    return downsample(*time_warp(t, x, y, sigma, rng), 4.0, rng)


def ds4_duration_quant(t: np.ndarray, x: np.ndarray, y: np.ndarray, q: float,
                       rng: np.random.Generator) -> Movement:
    return downsample(*duration_quant(t, x, y, q, rng), 4.0, rng)


METHODS: dict[str, Callable[..., Movement]] = {
    "gauss": gauss, "jitter": jitter, "downsample": downsample, "smooth": smooth,
    "canonical": canonical, "canonical_events": canonical_events,
    "canonical_events_pauses": canonical_events_pauses,
    "canonical_dst": canonical_dst,
    "downsample_low": downsample, "uniform_clock": uniform_clock, "combo": combo,
    "time_warp": time_warp, "duration_quant": duration_quant,
    "ds4_time_warp": ds4_time_warp, "ds4_duration_quant": ds4_duration_quant,
}


def apply(method: str, strength: float, t: np.ndarray, x: np.ndarray, y: np.ndarray,
          rng: np.random.Generator) -> Movement:
    if method == "none":
        return t, x, y
    return METHODS[method](t, x, y, strength, rng)
