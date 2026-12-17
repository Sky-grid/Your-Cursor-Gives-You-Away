"""R-U map with the published baselines (2026-12-06): residual risk R against each of the seven scorecard
preservation measures, Findlater, rows with R_families == "max" of results/phase10/prior_scorecard_findlater.csv.

Groups: ours (canonicalization K, combinations, Phase 10 tolerance points), downsampling (= Leiva & Huang time-based
sampling), the published baselines (anonymize.PRIOR), the other earlier defenses, raw. Thin lines join the pairs the
approved paired comparison judged (results/phase10/paired_findlater.csv, matched). Vertical lines: the risk targets
(1/2, 1/4, 1/8 of raw R). Lower-is-better measures are drawn with the axis flipped, so up is better in every panel.
Palette: dataviz reference slots 1-3 (validated all-pairs, light); marker shape is the second channel.
Usage: uv run python -I -W ignore scripts/phase10_ru_map.py [--out results/phase10/ru_map_prior_1206.png]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from anonymize import PRIOR  # noqa: E402
from phase10_paired import OURS  # noqa: E402
from scorecard import PRESERVATION  # noqa: E402

DOWN = ["down8", "down7", "down6", "down4", "down2", "down1"]
TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
GROUPS = [  # name, members, colour, marker
    ("우리 방법 (운동 정규화·조합·허용 오차)", OURS, "#257de0", "o"),
    ("다운샘플 (Leiva & Huang 시간 기반 샘플링)", DOWN, "#f47230", "s"),
    ("공개된 기존 방법 5종 (이번 실행)", list(PRIOR), "#00b894", "^"),
]
TITLES = {"path_dev": "경로 편차 (%)  ↓", "shape_dev": "모양 편차 (%)  ↓", "speed_r": "속도 상관  ↑",
          "mk_rho": "MacKenzie 지표 상관  ↑", "kin_rho": "운동학 지표 상관  ↑",
          "ci_overlap_all": "결론 신뢰구간 겹침  ↑", "preserved": "유지된 결론 비율  ↑"}
YLIM = {"path_dev": (0, 17), "shape_dev": (0, 15), "speed_r": (-0.25, 1.02)}
SHORT = {"k1": "K1", "k2": "K2", "k4_down8": "K4+8Hz", "dft1": "DFT1", "pbp16": "PBP16", "cspeed16": "CS16",
         "tol_e0_d0.2_s0.075": "tol", "down1": "1Hz", "down4": "4Hz", "down6": "6Hz", "k4": "K4", "down7": "7Hz",
         "k2_down8": "K2+8Hz"}
LABEL = ["k1", "dft1", "k2", "pbp16", "k4_down8", "cspeed16", "tol_e0_d0.2_s0.075", "down1"]
SHORT["smooth400"] = "스무딩400"
NUDGE = {  # (measure, condition): label offset in points, alignment, leader line; where the default collides
    ("ci_overlap_all", "cspeed16"): (-14, 22, "right", True), ("ci_overlap_all", "pbp16"): (-5, -10, "right", False),
    ("preserved", "pbp16"): (5, -10, "left", False), ("preserved", "cspeed16"): (5, -10, "left", False),
    ("preserved", "k4_down8"): (-5, 4, "right", False), ("kin_rho", "dft1"): (-5, 4, "right", False),
    ("kin_rho", "k2"): (5, -10, "left", False), ("ci_overlap_all", "dft1"): (5, -10, "left", False),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase10/ru_map_prior_1206.png")
    a = ap.parse_args()
    out = ROOT / a.out
    if out.exists():
        raise SystemExit(f"{out.name} exists; not overwriting")
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})
    card = pd.read_csv(ROOT / "results/phase10/prior_scorecard_findlater.csv").set_index("condition")
    card = card[card.R_families == "max"]
    pairs = pd.read_csv(ROOT / "results/phase10/paired_findlater.csv")
    pairs = pairs[pairs.matched]
    grouped = set(OURS) | set(DOWN) | set(PRIOR) | {"raw"}
    other = [c for c in card.index if c not in grouped]
    raw_r = card.at["raw", "R_within"]

    fig, axes = plt.subplots(2, 4, figsize=(17, 8.6), dpi=150)
    for ax, m in zip(axes.flat, PRESERVATION):
        lo_better = not PRESERVATION[m]
        ax.set_facecolor(SURF)
        ax.grid(True, color=GRID, linewidth=0.8, linestyle="-")
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=8)
        lo, hi = YLIM.get(m, (min(card[m].min(), 0.4) - 0.03, 1.02))
        clip = lambda v: min(max(v, lo), hi)  # noqa: E731
        for frac, lab in ((2, "1/2"), (4, "1/4"), (8, "1/8")):
            ax.axvline(raw_r / frac, color="#b0b0b0", linewidth=1, zorder=1)
            ax.text(raw_r / frac, 1.01, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=7.5, color=TEXT2)
        for _, p in pairs.iterrows():
            ax.plot([card.at[p.defense, "R_within"], card.at[p.partner, "R_within"]],
                    [clip(card.at[p.defense, m]), clip(card.at[p.partner, m])], color="#8a8a8a", linewidth=1.2,
                    zorder=2)
        ax.scatter(card.loc[other, "R_within"], card.loc[other, m].map(clip), s=34, marker="D", color="#bdbdbd",
                   edgecolor=SURF, linewidth=1, zorder=3)
        for _name, members, colour, marker in GROUPS:
            sub = card.loc[[c for c in members if c in card.index]]
            ax.scatter(sub.R_within, sub[m].map(clip), s=46, marker=marker, color=colour, edgecolor=SURF,
                       linewidth=1.2, zorder=4)
        ax.scatter([raw_r], [clip(card.at["raw", m])], s=90, marker="*", color=TEXT, edgecolor=SURF, linewidth=1,
                   zorder=5)
        for c in card.index:
            v = card.at[c, m]
            y = clip(v)
            if c not in LABEL and v == y:
                continue
            txt = SHORT.get(c, c) + ("" if v == y else f" ({v:.1f}, 축 밖)")
            dx, dy, ha, lead = NUDGE.get((m, c), (5, 4, "left", False))
            ax.annotate(txt, (card.at[c, "R_within"], y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                        color=TEXT, ha=ha, zorder=6,
                        arrowprops={"arrowstyle": "-", "color": TEXT2, "linewidth": 0.6} if lead else None)
        ax.annotate("원본", (raw_r, clip(card.at["raw", m])), xytext=(-6, -12), textcoords="offset points",
                    fontsize=7.5, color=TEXT, ha="right")
        ax.set_xlim(0, 90)
        ax.set_ylim((hi, lo) if lo_better else (lo, hi))
        ax.set_title(TITLES[m] + ("   (축을 뒤집어 위가 좋음)" if lo_better else ""), fontsize=9.5, color=TEXT,
                     loc="left", pad=14)
        ax.set_xlabel("잔여 위험 R (%, 왼쪽이 안전)", fontsize=8, color=TEXT2)

    leg = axes.flat[-1]
    leg.axis("off")
    handles = [Line2D([], [], marker=mk, linestyle="", markersize=8, markerfacecolor=c, markeredgecolor=SURF,
                      label=n) for n, _members, c, mk in GROUPS]
    handles += [Line2D([], [], marker="D", linestyle="", markersize=7, markerfacecolor="#bdbdbd",
                       markeredgecolor=SURF, label="그 밖의 이전 방어 (노이즈, 스무딩 등)"),
                Line2D([], [], marker="*", linestyle="", markersize=11, markerfacecolor=TEXT, markeredgecolor=SURF,
                       label="원본 (보호 없음)"),
                Line2D([], [], color="#8a8a8a", linewidth=1.2, label="짝 비교로 판정된 짝 (위험 차 2%p 이하)"),
                Line2D([], [], color="#b0b0b0", linewidth=1, label="위험 목표: 원본 R의 1/2, 1/4, 1/8")]
    leg.legend(handles=handles, loc="upper left", frameon=False, fontsize=8.5, labelcolor=TEXT, borderaxespad=0)
    leg.text(0, 0.18, "읽는 법: 각 칸은 보존 측정 하나.\n왼쪽 위로 갈수록 위험이 낮고 잘 보존한다.\n"
             "Findlater, 신경망·LDA·CCS 중 가장 강한 공격자 기준.\nMouseFaker는 걸러 내는 공격자 때문에 원본과 같은 위험.",
             transform=leg.transAxes, fontsize=8, color=TEXT2, va="top", linespacing=1.6)
    fig.suptitle("위험–보존 지도 (Findlater): 우리 방법, 다운샘플, 공개된 기존 방법", x=0.01, ha="left", fontsize=12,
                 color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, facecolor=SURF)
    print("->", out)


if __name__ == "__main__":
    main()
