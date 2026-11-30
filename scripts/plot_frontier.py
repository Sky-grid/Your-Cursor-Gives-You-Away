"""Privacy-utility frontier figure for phase 2 (paper figure, static PNG + PDF).

x (shared): linkage risk = adaptive attacker Top-1 (%), within-task, held-out users.
Panels (small multiples, one y-scale each):
  (a) Fitts throughput relative error (%)            lower is better
  (b) kinematic fidelity: mean Spearman rho of peak speed, submovements,
      max lateral deviation and path efficiency        higher is better
  (c) task recognition accuracy (%)                    higher is better
Each anonymizer is one line through its strength levels; the raw data ("none") is a
reference point. With several seeds, points are means and bars are 95% t-intervals.

Colors: the dataviz reference categorical palette, slots 1-7 in fixed order (validated:
adjacent CVD dE >= 9.1, normal-vision dE >= 19.6; three slots < 3:1 contrast, so every
series also has its own marker; six series are identified by the legend, not direct labels,
because their weakest settings crowd around the raw point).

Usage: uv run python -I scripts/plot_frontier.py
"""

import glob
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from scipy import stats

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "phase2"
OUT = ROOT / "figures"
KIN = ["kin_rho_peak_speed", "kin_rho_n_submoves", "kin_rho_max_lateral", "kin_rho_path_eff"]
SERIES = [  # fixed order -> fixed palette slot
    ("canonical_dst", "Motor canonicalization (K sine terms)", "#2a78d6", "o"),
    ("downsample", "Downsample", "#eb6834", "s"),
    ("gauss", "Gaussian noise", "#1baf7a", "^"),
    ("jitter", "Time jitter", "#eda100", "D"),
    ("smooth", "Smoothing", "#e87ba4", "v"),
    ("canonical_events", "Canonicalization, event times kept", "#008300", "P"),
    ("canonical", "Linear blend α (invertible)", "#4a3aa7", "X"),
    ("combo", "Canonicalization K + downsampling", "#e34948", "*"),
]
# Weakest -> strongest ordering per method (a lower rate / fewer terms is stronger).
DESCENDING = {"downsample", "canonical_dst"}  # combo levels are ordered weak -> strong
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load() -> pd.DataFrame:
    files = sorted(glob.glob(str(RESULTS / "privacy_utility_seed*_full.csv")))
    if files:
        frame = pd.concat([pd.read_csv(f).assign(seed=f.split("seed")[1][0]) for f in files])
        dst = [pd.read_csv(f).assign(seed=f.split("seed")[1][0])
               for f in sorted(glob.glob(str(RESULTS / "privacy_utility_seed*_dst.csv")))]
        if dst:
            dst = pd.concat(dst)
            # K = 0 is canonical(alpha = 1); reuse those runs as the end point of the K curve.
            end = frame[(frame.method == "canonical") & (frame.strength == 1.0)].assign(
                method="canonical_dst", strength=0.0)
            frame = pd.concat([frame, dst[dst.method == "canonical_dst"], end])
        p3 = [pd.read_csv(f).assign(seed=f.split("seed")[1][0])
              for f in sorted(glob.glob(str(RESULTS / "privacy_utility_seed*_p3.csv")))]
        if p3:
            p3 = pd.concat(p3)
            low = p3[p3.method == "downsample_low"].assign(method="downsample")  # extends 30..4 Hz
            frame = pd.concat([frame, low, p3[p3.method == "combo"]])
    else:  # single-seed preview from the first runs
        v1 = pd.read_csv(RESULTS / "privacy_utility_seed1_v1.csv")
        v1["method"] = v1["method"].replace({"canonical": "canonical_events"})
        canon = pd.read_csv(RESULTS / "privacy_utility_seed1_canon.csv")
        frame = pd.concat([v1, canon[canon.method == "canonical"]]).assign(seed=0)
    frame["risk"] = 100 * frame["adaptive_within_top1"]
    frame["tp_err"] = 100 * frame["tp_rel_err"]
    frame["kin"] = frame[KIN].mean(axis=1, skipna=True)
    frame["task"] = 100 * frame["task_acc"]
    return frame


def summary(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    def ci(values: pd.Series) -> float:
        n = values.notna().sum()
        return float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return frame.groupby(["method", "strength"]).agg(
        x=("risk", "mean"), x_ci=("risk", ci), y=(column, "mean"), y_ci=(column, ci)).reset_index()


def main() -> None:
    frame = load()
    seeds = frame.seed.nunique()
    panels = [("tp_err", "(a) Throughput error (%)  ↓ better"),
              ("kin", "(b) Kinematic fidelity (mean ρ)  ↑ better"),
              ("task", "(c) Task recognition (%)  ↑ better")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharex=True)
    for ax, (column, title) in zip(axes, panels, strict=True):
        data = summary(frame, column)
        raw = data[data.method == "none"].iloc[0]
        ax.axhline(raw.y, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.axvline(raw.x, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.scatter([raw.x], [raw.y], s=46, color=INK, zorder=4, edgecolor="white", linewidth=1.5)
        ax.annotate("raw", (raw.x, raw.y), xytext=(6, -12), textcoords="offset points",
                    ha="left", fontsize=8, color=INK)
        for method, label, color, marker in SERIES:
            # Weakest to strongest; for downsampling a lower rate is stronger.
            part = data[data.method == method].sort_values(
                "strength", ascending=method not in DESCENDING)
            if part.empty:
                continue
            xs = np.concatenate([[raw.x], part.x])
            ys = np.concatenate([[raw.y], part.y])
            ax.plot(xs, ys, color=color, lw=2, zorder=2, solid_capstyle="round")
            ax.errorbar(part.x, part.y, xerr=part.x_ci, yerr=part.y_ci, fmt="none",
                        ecolor=color, elinewidth=1, capsize=0, zorder=2)
            ax.scatter(part.x, part.y, s=40, color=color, marker=marker, zorder=3,
                       edgecolor="white", linewidth=1.5, label=label)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[1].set_xlabel("Linkage risk: adaptive-attacker Top-1 within task (%)  ← more private")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8, markerscale=1.4,
               bbox_to_anchor=(0.5, -0.02))
    note = f"166 held-out users, k = 25 movements; {seeds} seed(s)" + (
        "; bars = 95% CI" if seeds > 1 else "; single-seed preview")
    fig.text(0.99, 0.995, note, ha="right", va="top", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.12, 1, 0.97))
    OUT.mkdir(exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"privacy_utility_frontier.{suffix}", dpi=220, bbox_inches="tight")
    print(f"saved figures/privacy_utility_frontier.png ({seeds} seed(s))")


if __name__ == "__main__":
    main()
