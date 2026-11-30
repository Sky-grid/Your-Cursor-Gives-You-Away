"""Manuscript figures that are not produced by the experiment scripts (run from mouse_privacy_study/).

  fig_overview.png     threat model and evaluation pipeline (schematic)
  fig_longterm.png     linkage Top-1 by day gap: DFL (LDA, neural) and Bogazici (three attackers)
  fig_ru_map.png       risk-utility map: residual risk (max adaptive Top-1 over attacker families) against one
                       preservation measure per level (results/phase8/scorecard.csv from scripts/scorecard.py)

Numbers for DFL come from PHASE1_REPORT.md (5 splits); Bogazici and the scorecard are read from results/.

Usage: uv run python -I paper/make_paper_figures.py
"""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from scipy import stats

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"
INK, MUTED, GRID = "#151B2E", "#5B6C8F", "#E3E7EE"
RISK, SLATE, LIGHT = "#E4572E", "#5B6C8F", "#9AA5BA"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def style(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def ci(values: pd.Series) -> tuple[float, float]:
    values = values.dropna()
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean()), float(half)


def overview() -> None:
    fig, ax = plt.subplots(figsize=(7.16, 2.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    boxes = [
        (0.1, "Cursor logs\n(5 datasets,\n721 users)", "#EEF1F6", INK),
        (2.1, "Anonymizer\n(applied at collection\nto gallery and probe)", "#EEF1F6", INK),
        (4.1, "Attacker families\nLDA · CCS 2011 SVM ·\nSapiMouse FCN · ours", INK, "white"),
        (6.1, "1:N linkage\nenrol → probe →\nrank users", "#EEF1F6", INK),
        (8.1, "Risk = max Top-1\nover attackers\n+ utility", INK, "white"),
    ]
    for x, text, face, color in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.25), 1.75, 1.5, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=face, ec="none"))
        ax.text(x + 0.875, 2.0, text, ha="center", va="center", color=color, fontsize=8.5)
    for x in (1.85, 3.85, 5.85, 7.85):
        ax.add_patch(FancyArrowPatch((x + 0.02, 2.0), (x + 0.23, 2.0), arrowstyle="-|>", mutation_scale=10,
                                     color=MUTED, lw=1.2))
    ax.add_patch(FancyArrowPatch((2.95, 1.2), (4.95, 1.2), connectionstyle="arc3,rad=0.45", arrowstyle="-|>",
                                 mutation_scale=10, color=RISK, lw=1.2))
    ax.text(3.95, 0.45, "adaptive: every attacker is re-trained on anonymized training users",
            ha="center", va="center", color=RISK, fontsize=8)
    ax.text(5.0, 3.05, "Checks: adaptive re-training · inversion test · timestamp control",
            ha="center", va="center", color=MUTED, fontsize=8, style="italic")
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "fig_overview.png", dpi=400, facecolor="white")
    plt.close(fig)


def longterm() -> None:
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.16, 2.7), sharey=True, gridspec_kw={"width_ratios": [4, 4, 3]})
    # DFL, 21 users, enrol on the first day; session-level Top-1, 5 splits (PHASE1_REPORT.md).
    bins = ["Same day", "1–3 d", "4–14 d", "> 14 d"]
    dfl = {"Hand-crafted + LDA": ([24.4, 35.4, 15.2, 3.2], None, LIGHT),
           "Neural (ours)": ([36.9, 54.1, 41.1, 51.4], [6.1, 4.0, 1.7, 2.3], RISK)}
    x = np.arange(len(bins))
    for i, (name, (vals, err, color)) in enumerate(dfl.items()):
        a.bar(x + (i - 0.5) * 0.36, vals, 0.36, yerr=err, color=color, label=name, capsize=2,
              error_kw={"elinewidth": 0.8, "ecolor": INK})
    a.axhline(100 / 21, color=MUTED, ls=":", lw=1)
    a.set_xticks(x, bins)
    a.set_title("(a) DFL, 21 users", loc="left", fontsize=9, color=INK)
    a.set_ylabel("Top-1 (%)")
    a.legend(frameon=False, fontsize=7, loc="upper left", ncol=1)
    style(a)
    frames = [pd.read_csv(p) for p in sorted((ROOT / "results" / "phase4").glob("bogazici_seed*.csv"))]
    bog = pd.concat(frames)
    bog = bog[bog.protocol == "enrol1"].groupby(["group", "attacker", "seed"]).top1.mean().reset_index()
    order = ["1-3 days", "4-7 days", "8-14 days", ">14 days"]
    labels = ["1–3 d", "4–7 d", "8–14 d", "> 14 d"]
    names = {"lda": ("Hand-crafted + LDA", LIGHT), "fcn": ("SapiMouse FCN", SLATE), "neural": ("Neural (ours)", RISK)}
    x = np.arange(len(order))
    for i, (key, (name, color)) in enumerate(names.items()):
        stats_ = [ci(bog[(bog.group == g) & (bog.attacker == key)].top1 * 100) for g in order]
        b.bar(x + (i - 1) * 0.27, [m for m, _ in stats_], 0.27, yerr=[h for _, h in stats_], color=color,
              label=name, capsize=2, error_kw={"elinewidth": 0.8, "ecolor": INK})
    b.axhline(100 / 19, color=MUTED, ls=":", lw=1)
    b.set_xticks(x, labels)
    b.set_title("(b) Bogazici, 19 users", loc="left", fontsize=9, color=INK)
    b.legend(frameon=False, fontsize=7, loc="upper right", ncol=1)
    b.set_ylim(0, 105)
    style(b)
    # Buffalo, 148 users, sessions about 4 weeks apart (results/phase7, scripts/buffalo.py)
    buf = pd.concat([pd.read_csv(p) for p in sorted((ROOT / "results" / "phase7").glob("buffalo_raw_seed*.csv"))])
    buf = buf[buf.group == "all"].groupby(["protocol", "attacker", "seed"]).top1.mean().reset_index()
    border = ["s1->s2", "s1->s3", "s12->s3"]
    x = np.arange(len(border))
    for i, (key, (name, color)) in enumerate(names.items()):
        stats_ = [ci(buf[(buf.protocol == g) & (buf.attacker == key)].top1 * 100) for g in border]
        c.bar(x + (i - 1) * 0.27, [m for m, _ in stats_], 0.27, yerr=[h for _, h in stats_], color=color,
              capsize=2, error_kw={"elinewidth": 0.8, "ecolor": INK})
    c.axhline(100 / 148, color=MUTED, ls=":", lw=1)
    c.set_xticks(x, ["~4 wk", "~8 wk", "2 enrol\n→ ~4 wk"], fontsize=7.5)
    c.set_title("(c) Buffalo, 148 users", loc="left", fontsize=9, color=INK)
    style(c)
    fig.text(0.5, 0.01, "Gap between enrolment and probe (dotted line: chance)",
             ha="center", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "fig_longterm.png", dpi=400, facecolor="white")
    plt.close(fig)


# Validated categorical palette (dataviz skill reference instance, light mode); identity is also carried by marker
# shape, the legend and direct labels, and every value is in the scorecard table.
SERIES = [  # name, scorecard conditions (weak -> strong), point labels, colour, marker
    ("Downsampling", ["down30", "down15", "down8", "down4", "down2", "down1"],
     ["30 Hz", "15", "8", "4", "2", "1 Hz"], "#2a78d6", "s"),
    ("Canonicalization", ["k6", "k4", "k2", "k1", "k0"], ["K=6", "4", "2", "1", "K=0"], "#eb6834", "o"),
    ("Gaussian noise", ["gauss2", "gauss4", "gauss8", "gauss16"], ["2 px", "4", "8", "16 px"], "#1baf7a", "^"),
    ("Timestamp jitter", ["jitter5", "jitter10", "jitter20", "jitter40"], ["5 ms", "10", "20", "40 ms"], "#eda100", "v"),
    ("Smoothing", ["smooth50", "smooth100", "smooth200", "smooth400"], ["50 ms", "100", "200", "400 ms"], "#e87ba4", "D"),
]
LABELS = {  # direct labels on panel (a): key -> (text, offset in points)
    "down1": ("1 Hz", (2, -13)), "down2": ("2 Hz", (3, 5)), "down4": ("4 Hz", (2, -11)), "k0": ("K=0", (-6, 7)),
    "k1": ("K=1", (5, 2)), "k2": ("K=2", (-4, 6)), "gauss16": ("16 px", (5, -2)), "smooth400": ("400 ms", (6, -3)),
    "jitter40": ("40 ms", (-10, 6)),
}
TARGETS = [(2, "½ raw R"), (4, "¼"), (8, "⅛")]
CONTROLS = {"raw": ("raw", INK, (-4, 6)), "events_kept": ("event times kept", LIGHT, (5, -9))}


def ru_map() -> None:
    """Risk-utility map (Duncan & Stokes 2004): residual risk against one preservation measure per panel; dotted
    lines mark the risk targets (1/2, 1/4, 1/8 of the raw-data risk)."""
    card = pd.read_csv(ROOT / "results" / "phase8" / "scorecard.csv").set_index("condition")
    card["preserved_pct"] = card.preserved * 100
    panels = [("shape_dev", "(a) L1 shape deviation (% of amplitude)  ↓ better", (-0.5, 22)),
              ("speed_r", "(b) L1 speed-profile correlation  ↑ better", (-0.05, 1.05)),
              ("mk_rho", "(c) L2 MacKenzie path measures, mean ρ  ↑ better", (-0.05, 1.05)),
              ("preserved_pct", "(d) L3 significant study effects preserved (%)  ↑ better", (55, 103))]
    raw_risk = float(card.at["raw", "R_within"])
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.9), sharex=True)
    for ax, (col, title, ylim) in zip(axes.flat, panels, strict=True):
        for divisor, label in TARGETS:  # risk targets: 1/2, 1/4 and 1/8 of the raw-data risk
            ax.axvline(raw_risk / divisor, color=LIGHT, ls=":", lw=1, zorder=1)
            if col == "shape_dev":
                ax.text(raw_risk / divisor + 0.8, ylim[1], label, ha="left", va="top", fontsize=6.5, color=MUTED)
        for name, keys, tags, color, marker in SERIES:
            part = card.loc[[k for k in keys if k in card.index and pd.notna(card.at[k, col])]]
            if part.empty:
                continue
            ax.plot(part.R_within, part[col], color=color, lw=1.6, zorder=2)
            full = part.R_families == "max"
            ax.scatter(part.R_within[full], part[col][full], color=color, marker=marker, s=26, zorder=3,
                       edgecolors="white", linewidths=0.8, label=name)
            ax.scatter(part.R_within[~full], part[col][~full], facecolors="white", edgecolors=color, marker=marker,
                       s=26, linewidths=1.2, zorder=3)
            if col == "shape_dev":  # direct labels on one panel only: the levels discussed in the text
                for key in part.index.intersection(list(LABELS)):
                    text, offset = LABELS[key]
                    ax.annotate(text, (part.at[key, "R_within"], part.at[key, col]), textcoords="offset points",
                                xytext=offset, fontsize=6.5, color=INK)
        for key, (label, color, offset) in CONTROLS.items():
            if pd.notna(card.at[key, col]):
                ax.scatter([card.at[key, "R_within"]], [card.at[key, col]], color=color, marker="*", s=50, zorder=4,
                           edgecolors="white", linewidths=0.6)
                if (card.at[key, col] - ylim[0]) / (ylim[1] - ylim[0]) < 0.1:  # keep the label inside the panel
                    offset = (offset[0], 4)
                ax.annotate(label, (card.at[key, "R_within"], card.at[key, col]), textcoords="offset points",
                            xytext=offset, ha="right" if key == "raw" else "left", fontsize=6.5, color=MUTED)
        ax.set_title(title, loc="left", fontsize=8, color=INK)
        ax.set_ylim(*ylim)
        ax.set_xlim(0, 90)
        style(ax)
    fig.supxlabel("Residual risk R: maximum adaptive Top-1 within task (%)   ← more private", fontsize=8.5, color=INK,
                  y=0.075)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, marker="o", mfc="white", ls="", ms=5))
    labels.append("Open: neural attacker only (R is a lower bound)")
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(pad=0.3, rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "fig_ru_map.png", dpi=400, facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    overview()
    longterm()
    ru_map()
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("fig_*.png"))))


if __name__ == "__main__":
    main()
