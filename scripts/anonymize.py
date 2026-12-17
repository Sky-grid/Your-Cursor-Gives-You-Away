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


# ---- Published protection methods re-implemented as baselines (user approval 2026-12-05, "후보 5개 전부";
# sources and the choices made where a source is ambiguous: reports/마우스 움직임 보호 선행 연구.md).

def mousefaker(t: np.ndarray, x: np.ndarray, y: np.ndarray, sigma_max: float,
               rng: np.random.Generator) -> Movement:
    """Fake-point injection of Leiva, Arapakis & Iordanou (CHIIR 2021; the MouseFaker extension).

    After every real event except the last, one fake event is inserted within a radius sigma of the real point
    (magnitude uniform in [0, sigma], direction uniform; the paper describes both N(0, sigma) and "ranges randomly
    from 0 to sigma") at a time strictly between this event and the next. The real events are kept, so start,
    end and duration are kept. sigma ~ U(0, sigma_max) per movement, as in the paper's re-training setting
    (U(0, 1) px). Coordinates are kept non-negative. Every other event of the release is a real one: an attacker
    who knows the scheme recovers the raw movement exactly (release[0::2]).
    """
    n = len(t)
    if n < 2:
        return t, x, y
    sigma = rng.uniform(0.0, sigma_max)
    radius = rng.uniform(0.0, sigma, n - 1)
    angle = rng.uniform(0.0, 2 * np.pi, n - 1)
    u = rng.uniform(np.nextafter(0.0, 1.0), 1.0, n - 1)
    out_t, out_x, out_y = (np.empty(2 * n - 1) for _ in range(3))
    out_t[0::2], out_x[0::2], out_y[0::2] = t, x, y
    out_t[1::2] = t[:-1] + u * np.diff(t)
    out_x[1::2] = np.maximum(x[:-1] + radius * np.cos(angle), 0.0)
    out_y[1::2] = np.maximum(y[:-1] + radius * np.sin(angle), 0.0)
    return out_t, out_x, out_y


def kloak(t: np.ndarray, x: np.ndarray, y: np.ndarray, max_delay: float,
          rng: np.random.Generator) -> Movement:
    """kloak-style release (Monaco & Tappert 2016; vmonaco/kloak and the Whonix fork, default max delay 100 ms).

    Each event is released after a delay U(0, max_delay) ms; a release never precedes the previous one (kloak
    raises the lower bound to keep the order), and events released at the same instant are merged into one jump
    to the last of their positions (the Whonix fork merges small pointer moves into a few jumps; its exact rule is
    not documented, this is our reading). The release clock is shifted so the first event keeps t[0], as for the
    other methods; the last position is kept, the duration changes.
    """
    release = np.maximum.accumulate(t + rng.uniform(0.0, max_delay, len(t)))
    keep = np.append(release[1:] != release[:-1], True)
    return release[keep] - release[keep][0] + t[0], x[keep], y[keep]


def _subset(t: np.ndarray, x: np.ndarray, y: np.ndarray, keep: np.ndarray) -> Movement:
    keep = keep.copy()
    keep[[0, -1]] = True  # the first and last points are always kept
    return t[keep], x[keep], y[keep]


def rsl(t: np.ndarray, x: np.ndarray, y: np.ndarray, m: float,
        rng: np.random.Generator) -> Movement:
    """Leiva & Huang (2015) RSL: keep every m-th point by index (original times), plus the last."""
    del rng
    keep = np.zeros(len(t), dtype=bool)
    keep[::int(m)] = True
    return _subset(t, x, y, keep)


def rsn(t: np.ndarray, x: np.ndarray, y: np.ndarray, m: float,
        rng: np.random.Generator) -> Movement:
    """Leiva & Huang (2015) RSN: keep about len/m original points evenly spaced in arc length (the point at or
    after each of ceil(len/m) equally spaced path distances), plus the first and last."""
    del rng
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    keep = np.zeros(len(t), dtype=bool)
    if s[-1] > 0:
        targets = np.linspace(0.0, s[-1], max(2, int(np.ceil(len(t) / m))))
        keep[np.minimum(np.searchsorted(s, targets, side="left"), len(t) - 1)] = True
    return _subset(t, x, y, keep)


def idt(t: np.ndarray, x: np.ndarray, y: np.ndarray, d_px: float,
        rng: np.random.Generator) -> Movement:
    """Leiva & Huang (2015) IDT: keep a point only if it is more than d_px from the previously kept point."""
    del rng
    keep = np.zeros(len(t), dtype=bool)
    lx, ly = x[0], y[0]
    for i in range(1, len(t)):
        if np.hypot(x[i] - lx, y[i] - ly) > d_px:
            keep[i], lx, ly = True, x[i], y[i]
    return _subset(t, x, y, keep)


def pbp(t: np.ndarray, x: np.ndarray, y: np.ndarray, gap_ms: float,
        rng: np.random.Generator) -> Movement:
    """Leiva & Huang (2015) PBP: keep a point when the time gap to the previous point exceeds gap_ms."""
    del rng
    keep = np.zeros(len(t), dtype=bool)
    keep[1:] = np.diff(t) > gap_ms
    return _subset(t, x, y, keep)


def dft_trunc(t: np.ndarray, x: np.ndarray, y: np.ndarray, harmonics: float,
              rng: np.random.Generator) -> Movement:
    """Fourier truncation without noise (the transform of Rastogi & Nath 2010 / Bozkir et al. 2021 FPA, here on
    the raw trajectory): on a uniform 60 Hz clock (as canonical), keep the DC term and the first `harmonics` DFT
    coefficients of x(t) and y(t), zero the others and invert. No boundary condition: start and end are not kept,
    unlike canonical_dst, which keeps the minimum-jerk path and truncates only the residual in a sine basis."""
    del rng
    grid, gx, gy = canonical(t, x, y, 0.0, np.random.default_rng(0))  # 60 Hz clock only
    k = int(harmonics)
    fx, fy = np.fft.rfft(gx), np.fft.rfft(gy)
    fx[k + 1:], fy[k + 1:] = 0, 0
    return grid, np.fft.irfft(fx, len(grid)), np.fft.irfft(fy, len(grid))


def const_speed(t: np.ndarray, x: np.ndarray, y: np.ndarray, eps_px: float,
                rng: np.random.Generator) -> Movement:
    """Constant-speed resampling after Promesse (Primault et al. 2015): resample the path every eps_px of arc
    length and spread the timestamps uniformly over the original duration. Unlike Promesse, the first and last
    points are kept (a pointing movement needs them). Geometry stays; the velocity profile goes."""
    del rng
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    if len(t) < 2 or s[-1] <= 0:
        return t, x, y
    targets = np.arange(0.0, s[-1], eps_px)
    targets = np.append(targets, s[-1]) if targets[-1] < s[-1] else targets
    return np.linspace(t[0], t[-1], len(targets)), np.interp(targets, s, x), np.interp(targets, s, y)


METHODS: dict[str, Callable[..., Movement]] = {
    "gauss": gauss, "jitter": jitter, "downsample": downsample, "smooth": smooth,
    "canonical": canonical, "canonical_events": canonical_events,
    "canonical_events_pauses": canonical_events_pauses,
    "canonical_dst": canonical_dst,
    "downsample_low": downsample, "uniform_clock": uniform_clock, "combo": combo,
    "time_warp": time_warp, "duration_quant": duration_quant,
    "ds4_time_warp": ds4_time_warp, "ds4_duration_quant": ds4_duration_quant,
    "mousefaker": mousefaker, "kloak": kloak, "rsl": rsl, "rsn": rsn, "idt": idt, "pbp": pbp,
    "dft_trunc": dft_trunc, "const_speed": const_speed,
}
PRIOR_RANDOM = {"mousefaker", "kloak"}  # published baselines that draw noise (re-drawn per split seed)
# Their scorecard names and levels (2026-12-05). mousefaker: sigma_max 1 px (the paper's re-training setting) and
# 16 px (our extension, = gauss16); kloak: max delay 50, 100 (default) and 200 ms; the compression methods at the
# kept fractions 1/4 and 1/16 of the points (Leiva & Huang calibrate by compression ratio; on the Findlater windows
# rsl keeps 0.266 / 0.082, rsn 0.251 / 0.070, idt 15.8 px / 117 px keeps 0.250 / 0.0625, pbp 16 ms / 32 ms keeps
# 0.266 / 0.062; the event intervals are whole ms, so pbp cannot hit 1/4 exactly); dft_trunc with 6, 4, 2, 1
# harmonics (as canonical_dst K); const_speed every 2 px and 16 px.
PRIOR: dict[str, tuple[str, float]] = {
    "mousefaker1": ("mousefaker", 1.0), "mousefaker16": ("mousefaker", 16.0),
    "kloak50": ("kloak", 50.0), "kloak100": ("kloak", 100.0), "kloak200": ("kloak", 200.0),
    "rsl4": ("rsl", 4.0), "rsl16": ("rsl", 16.0), "rsn4": ("rsn", 4.0), "rsn16": ("rsn", 16.0),
    "idt4": ("idt", 15.8), "idt16": ("idt", 117.0), "pbp4": ("pbp", 16.0), "pbp16": ("pbp", 32.0),
    "dft6": ("dft_trunc", 6.0), "dft4": ("dft_trunc", 4.0), "dft2": ("dft_trunc", 2.0), "dft1": ("dft_trunc", 1.0),
    "cspeed2": ("const_speed", 2.0), "cspeed16": ("const_speed", 16.0),
}


def apply(method: str, strength: float, t: np.ndarray, x: np.ndarray, y: np.ndarray,
          rng: np.random.Generator) -> Movement:
    if method == "none":
        return t, x, y
    return METHODS[method](t, x, y, strength, rng)
