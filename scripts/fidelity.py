"""Preservation levels 1 and 2 of every defense: trajectory fidelity and pointing-measure fidelity.

Defense evaluation (approved 2026-10-16): a defense is scored on protection (residual risk of the strongest
adaptive attacker) and on preservation at three levels (general to specific utility, Snoke et al. 2018):
L1 the trajectory itself, L2 the pointing measures computed from it, L3 the study conclusions
(conclusion_fidelity.py). scorecard.py joins all of them.

L1, per movement (Findlater, random sample of SAMPLE movements):

  path_dev    mean distance between raw and released positions at the same normalized time
              (50 points on tau in [0, 1]), in % of the movement amplitude: change of where the cursor
              was during the movement
  shape_dev   Hausdorff distance between the raw and released paths, each resampled to 50 points evenly
              spaced along its length, % of amplitude: change of the path shape regardless of timing
  speed_r     Pearson correlation of the raw and released speed profiles (20 bins on normalized time):
              preservation of the movement's temporal pattern
  endpoint_px distance between raw and released end points
  mt_err_ms   absolute change of movement duration

L2 adds the path accuracy measures of MacKenzie et al. (CHI 2001) on the Pointing trials of the sample:
target re-entry (tre), task axis crossing (tac), movement direction change (mdc), orthogonal direction change
(odc), movement variability (mv), movement error (me), movement offset (mo). Paths are resampled to 40 Hz
(their sampling rate) and expressed in the frame of the task axis (start position to target centre):
lateral = signed distance from the axis, along = progress along it. Our operationalization:
tac = sign changes of lateral, mdc = reversals of lateral motion, odc = reversals of motion along the axis,
tre = entries into the target (a circle of diameter W) after the first, mv = SD of lateral,
me = mean |lateral|, mo = mean lateral. Per measure: mk_rho = Spearman correlation of raw and released
per-trial values, mk_ratio = mean |released| / mean |raw| (1 = no bias).

Conditions: CONDITIONS by default. Extra conditions, run only when named in --conditions: the combination
defenses (anonymize.combo: canonicalization keeping K sine terms, then downsampling), named as in
adaptive_lda_ccs.py: k4_down8 (combo 1), k2_down8 (combo 2), k4_down4 (combo 3), k2_down4 (combo 4).
The movement sample depends only on SEED and the data, not on the conditions, so a run with other conditions
uses the same SAMPLE movements and measures as the main run.

Output: results/phase8/fidelity.csv (default); --out names another file in results/phase8
(combination run: fidelity_combo.csv).
--smoke: SMOKE_SAMPLE movements instead of SAMPLE (so a different sample), default conditions raw and k2_down4,
written to results/phase8/<out stem>_smoke.csv; under a minute after the data load.

Usage: uv run python -I scripts/fidelity.py [--conditions ...] [--out FILE] [--smoke]
  combination run:  ... --conditions k4_down8 k2_down8 k4_down4 k2_down4 --out fidelity_combo.csv
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from anonymize import COMBOS, PRIOR, apply  # noqa: E402
from attr_session_norm import released  # noqa: E402
from privacy_utility import windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase8"
SAMPLE, POINTS, BINS, SEED = 20_000, 50, 20, 20261013
MK_HZ = 40  # sampling rate of MacKenzie et al. (2001)
MK = ["tre", "tac", "mdc", "odc", "mv", "me", "mo"]
CONDITIONS = {  # scorecard name (as in attacker_max.csv) -> (method, strength)
    "raw": ("none", 0.0),
    "gauss2": ("gauss", 2.0), "gauss4": ("gauss", 4.0), "gauss8": ("gauss", 8.0), "gauss16": ("gauss", 16.0),
    "jitter5": ("jitter", 5.0), "jitter10": ("jitter", 10.0), "jitter20": ("jitter", 20.0), "jitter40": ("jitter", 40.0),
    "smooth50": ("smooth", 50.0), "smooth100": ("smooth", 100.0), "smooth200": ("smooth", 200.0),
    "smooth400": ("smooth", 400.0),
    "uniform_clock": ("uniform_clock", 60.0), "blend075": ("canonical", 0.75), "events_kept": ("canonical_events", 1.0),
    "down30": ("downsample", 30.0), "down15": ("downsample", 15.0), "down8": ("downsample", 8.0),
    "down4": ("downsample", 4.0), "down2": ("downsample_low", 2.0), "down1": ("downsample_low", 1.0),
    "k6": ("canonical_dst", 6.0), "k4": ("canonical_dst", 4.0), "k2": ("canonical_dst", 2.0),
    "k1": ("canonical_dst", 1.0), "k0": ("canonical", 1.0),
    "warp04": ("time_warp", 0.4), "quant500": ("duration_quant", 500.0), "ds4_warp04": ("ds4_time_warp", 0.4),
    "session_norm1": ("session_norm", 1.0),
}
# Combination defenses, selectable by name but not in the default list (k4_down8, k2_down8, k4_down4, k2_down4).
EXTRA = {f"k{terms}_down{hz:g}": ("combo", float(index)) for index, (terms, hz) in COMBOS.items()}
# Downsampling between 8 and 4 Hz (2026-12-01, mid-rate runs), also only when named: down7, down6.
EXTRA |= {"down7": ("downsample", 7.0), "down6": ("downsample", 6.0)}
EXTRA |= PRIOR  # published baselines (anonymize.PRIOR, 2026-12-05)
SMOKE_SAMPLE = 500


def on_tau(t: np.ndarray, x: np.ndarray, y: np.ndarray, n: int) -> np.ndarray:
    tau = (t - t[0]) / max(t[-1] - t[0], 1e-9)
    grid = np.linspace(0, 1, n)
    return np.stack([np.interp(grid, tau, x), np.interp(grid, tau, y)], axis=1)


def along_path(x: np.ndarray, y: np.ndarray, n: int) -> np.ndarray:
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    if s[-1] <= 0:
        return np.repeat([[x[0], y[0]]], n, axis=0)
    grid = np.linspace(0, s[-1], n)
    return np.stack([np.interp(grid, s, x), np.interp(grid, s, y)], axis=1)


def speed_profile(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    pts = on_tau(t, x, y, 4 * BINS + 1)
    step = np.hypot(*np.diff(pts, axis=0).T)
    return step.reshape(BINS, 4).sum(axis=1)


def reversals(v: np.ndarray) -> int:
    s = np.sign(v[v != 0])
    return int(np.count_nonzero(s[1:] != s[:-1]))


def mackenzie(t: np.ndarray, x: np.ndarray, y: np.ndarray, start: np.ndarray, goal: np.ndarray,
              width: float) -> dict:
    grid = np.arange(t[0], t[-1] + 1e-9, 1000.0 / MK_HZ)
    axis = goal - start
    length = float(np.linalg.norm(axis))
    if len(grid) < 4 or length == 0:
        return {}
    u = axis / length
    px, py = np.interp(grid, t, x) - start[0], np.interp(grid, t, y) - start[1]
    along, lateral = px * u[0] + py * u[1], -px * u[1] + py * u[0]
    inside = np.hypot(along - length, lateral) <= width / 2
    entries = int(inside[0]) + int(np.count_nonzero(inside[1:] & ~inside[:-1]))
    return {"tre": max(entries - 1, 0), "tac": reversals(lateral), "mdc": reversals(np.diff(lateral)),
            "odc": reversals(np.diff(along)), "mv": float(np.std(lateral, ddof=1)),
            "me": float(np.mean(np.abs(lateral))), "mo": float(np.mean(lateral))}


def measures(raw: tuple, rel: tuple, amplitude: float) -> dict:
    (t0, x0, y0), (t1, x1, y1) = raw, rel
    a, b = on_tau(t0, x0, y0, POINTS), on_tau(t1, x1, y1, POINTS)
    d = cdist(along_path(x0, y0, POINTS), along_path(x1, y1, POINTS))
    s0, s1 = speed_profile(t0, x0, y0), speed_profile(t1, x1, y1)
    r = float(np.corrcoef(s0, s1)[0, 1]) if s0.std() > 0 and s1.std() > 0 else np.nan
    return {"path_dev": float(np.mean(np.hypot(*(a - b).T)) / amplitude * 100),
            "shape_dev": float(max(d.min(axis=1).max(), d.min(axis=0).max()) / amplitude * 100),
            "speed_r": r, "endpoint_px": float(np.hypot(x1[-1] - x0[-1], y1[-1] - y0[-1])),
            "mt_err_ms": float(abs((t1[-1] - t1[0]) - (t0[-1] - t0[0])))}


def main() -> None:
    parser = argparse.ArgumentParser()
    # default: every CONDITIONS entry (EXTRA only when named); with --smoke: raw and k2_down4
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS | EXTRA), default=None)
    parser.add_argument("--out", default="fidelity.csv")
    parser.add_argument("--smoke", action="store_true",
                        help=f"{SMOKE_SAMPLE} movements, output <out stem>_smoke.csv")
    args = parser.parse_args()
    conditions = args.conditions or (["raw", "k2_down4"] if args.smoke else list(CONDITIONS))
    out = f"{Path(args.out).stem}_smoke.csv" if args.smoke else args.out
    raw, meta = windows()
    meta = meta.reset_index(drop=True)
    meta["user"] = meta["user"].astype(str)
    rng = np.random.default_rng(SEED)
    valid = np.flatnonzero((meta.amplitude.fillna(0) > 0).to_numpy())
    sample = np.sort(rng.choice(valid, SMOKE_SAMPLE if args.smoke else SAMPLE, replace=False))
    start, goal = meta[["start_x", "start_y"]].to_numpy(float), meta[["target_x", "target_y"]].to_numpy(float)
    width = meta.width.to_numpy(float)
    pointing = [k for k, i in enumerate(sample) if meta.task[i] == "Pointing"]

    def mk_frame(moves: list) -> pd.DataFrame:
        return pd.DataFrame([mackenzie(*moves[k], start[sample[k]], goal[sample[k]], width[sample[k]])
                             for k in pointing], columns=MK)

    raw_mk = mk_frame([raw[i] for i in sample])
    rows = []
    for name in conditions:
        method, strength = (CONDITIONS | EXTRA)[name]
        if method == "session_norm":
            moves = released(raw, meta, method, strength)  # needs each user's whole session
            rel = [moves[i] for i in sample]
        else:
            r = np.random.default_rng(SEED)
            rel = [raw[i] if method == "none" else apply(method, strength, *raw[i], r) for i in sample]
        per = pd.DataFrame([measures(raw[i], m, float(meta.amplitude[i])) for i, m in zip(sample, rel, strict=True)])
        row = {"condition": name, "method": method, "strength": strength,
               **{f"{c}_median": float(per[c].median()) for c in per.columns},
               **{f"{c}_mean": float(per[c].mean()) for c in per.columns}}
        mk = mk_frame(rel)
        for c in MK:
            pair = pd.concat([raw_mk[c], mk[c]], axis=1).dropna()
            varied = pair.iloc[:, 0].nunique() > 1 and pair.iloc[:, 1].nunique() > 1
            row[f"mk_rho_{c}"] = float(spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[0]) if varied else np.nan
            row[f"mk_ratio_{c}"] = float(pair.iloc[:, 1].abs().mean() / pair.iloc[:, 0].abs().mean())
        row["n_pointing"] = len(pointing)
        rows.append(row)
        print(f"  {name}: path {row['path_dev_median']:.2f}%  shape {row['shape_dev_median']:.2f}%  "
              f"speed r {row['speed_r_median']:.3f}  MacKenzie rho "
              + " ".join(f"{c} {row[f'mk_rho_{c}']:.2f}" for c in MK), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / out, index=False)


if __name__ == "__main__":
    main()
