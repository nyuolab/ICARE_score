#!/usr/bin/env python3
"""Re-export Exp3 triptychs from stored panel CSVs only (no recompute).
Copied plot logic from scripts/clinical_stats/run_exp3_score_gap.py;
changed OUT_DIR only (dpi/fonts already publication-grade).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "results" / "revision_r2" / "exp3"
OUT_DIR = REPO_ROOT / "results" / "revision_r2" / "figures_hires"

PLOT_ORDER = [
    "ICARE (2025)",
    "ICARE-Predefined (2025)",
    "BLEU-2 (2002)",
    "SembScore (2020)",
    "BERTScore (2019)",
    "GREEN (2024)",
    "1/RadCliQ-v1 (2022)",
    "RadGraph (2022)",
    "AlignScore (2023)",
    "CRIMSON (2026)",
]
METRIC_COLORS = {
    "ICARE (2025)": "#1A6FAF",
    "ICARE-Predefined (2025)": "#0B3C6F",
    "BLEU-2 (2002)": "#FF7F0E",
    "SembScore (2020)": "#2CA02C",
    "BERTScore (2019)": "#9467BD",
    "GREEN (2024)": "#D62728",
    "1/RadCliQ-v1 (2022)": "#8C564B",
    "RadGraph (2022)": "#E377C2",
    "AlignScore (2023)": "#7F7F7F",
    "CRIMSON (2026)": "#BCBD22",
}
HDR_BLUE = "#1A4A7A"
TITLE_FS, LABEL_FS, TICK_FS, LEGEND_FS, HDR_FS = 24, 22, 20, 17, 28
FIG_W = 28.0


def prepare_plot_df(trip: pd.DataFrame) -> pd.DataFrame:
    q_to_x = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3, "Q5": 4}
    df = trip.copy()
    df["x_pos"] = df["quintile"].map(q_to_x)
    for metric, sub in df.groupby("metric"):
        qs = sorted(sub["quintile"].unique(), key=lambda q: int(q[1:]))
        if len(qs) == 2:
            second = qs[1]
            df.loc[(df["metric"] == metric) & (df["quintile"] == second), "x_pos"] = 4
    return df


def is_icare_main(m: str) -> bool:
    return m == "ICARE (2025)"


def is_icare_pre(m: str) -> bool:
    return "Predefined" in m


def is_icare_any(m: str) -> bool:
    return is_icare_main(m) or is_icare_pre(m)


def add_header(fig, text: str, gap: float = 0.020) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tops = []
    for ax in fig.get_axes():
        try:
            bb = ax.title.get_window_extent(renderer)
            bb_fig = bb.transformed(fig.transFigure.inverted())
            if bb_fig.y1 > 0.45:
                tops.append(bb_fig.y1)
        except Exception:
            pass
    hdr_h = 1.05 / fig.get_figheight()
    hdr_bot = (max(tops) if tops else 0.88) + gap
    ax_h = fig.add_axes([0.0, hdr_bot, 1.0, hdr_h])
    ax_h.set_xlim(0, 1)
    ax_h.set_ylim(0, 1)
    ax_h.axis("off")
    ax_h.add_patch(
        FancyBboxPatch(
            (0, 0), 1, 1, boxstyle="square,pad=0", fc=HDR_BLUE, ec="none", transform=ax_h.transAxes
        )
    )
    ax_h.text(
        0.5,
        0.5,
        text,
        ha="center",
        va="center",
        fontsize=HDR_FS,
        fontweight="bold",
        color="white",
        transform=ax_h.transAxes,
    )


def plot_triptych(trip: pd.DataFrame, header: str, stem: str) -> None:
    df = prepare_plot_df(trip)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": TICK_FS,
            "axes.linewidth": 1.2,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "xtick.major.size": 5.5,
            "ytick.major.size": 5.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 8.2))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.78, bottom=0.28, wspace=0.34)
    panels = [
        ("indecision", 'Indecision Rate\n("Can\'t Say" / Tied Ratings)', (0.0, 1.05)),
        ("alignment", "Doctor-Metric\nAlignment Rate\n(Doctor = Metric)", (0.0, 1.05)),
        ("misalignment", "Doctor-Metric\nMisalignment Rate\n(Doctor ≠ Metric)", (0.0, 0.82)),
    ]
    present = [m for m in PLOT_ORDER if m in set(df["metric"])]
    for ax, (key, title, ylim) in zip(axes, panels):
        for metric in present:
            sub = df[df["metric"] == metric].sort_values("x_pos")
            ic = is_icare_any(metric)
            color = METRIC_COLORS.get(metric, "#444444")
            lw = 4.8 if is_icare_main(metric) else (3.7 if ic else 1.7)
            ms = 12.5 if is_icare_main(metric) else (10.8 if ic else 6.2)
            alpha = 1.0 if ic else 0.60
            zord = 5 if is_icare_main(metric) else (4 if ic else 2)
            ax.plot(
                sub["x_pos"].values,
                sub[key].values,
                color=color,
                lw=lw,
                marker="o",
                ms=ms,
                alpha=alpha,
                zorder=zord,
            )
        ax.set_xticks(range(5))
        ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"], fontsize=TICK_FS, fontweight="bold")
        ax.set_xlabel("Score-Gap Quintile\n(per Metric)", fontsize=LABEL_FS - 1, fontweight="bold", labelpad=12)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=TITLE_FS, fontweight="bold", pad=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=TICK_FS)
        for lab in ax.get_yticklabels():
            lab.set_fontweight("bold")
        if key == "indecision":
            ax.set_ylabel("Proportion of Samples", fontsize=LABEL_FS, fontweight="bold", labelpad=14)

    handles = []
    for metric in present:
        ic = is_icare_any(metric)
        color = METRIC_COLORS.get(metric, "#444444")
        lw = 4.4 if is_icare_main(metric) else (3.4 if ic else 1.7)
        ms = 12 if is_icare_main(metric) else (10 if ic else 6)
        handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                lw=lw,
                marker="o",
                ms=ms,
                alpha=1.0 if ic else 0.70,
                label=metric,
            )
        )
    axes[1].legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30),
        ncol=5,
        fontsize=LEGEND_FS,
        frameon=False,
        columnspacing=1.0,
        handlelength=2.2,
        handletextpad=0.5,
    )
    add_header(fig, header, gap=0.018)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", dpi=600, format="pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", bbox_inches="tight", dpi=600, format="png")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("radpref_panel_triptych.csv", "RadPref: score gap vs clinician certainty", "radpref_fig2a_triptych"),
        ("rexval_panel_triptych.csv", "ReXVal: score gap vs clinician certainty", "rexval_fig2a_triptych"),
    ]
    for csv_name, header, stem in jobs:
        path = SRC_DIR / csv_name
        trip = pd.read_csv(path)
        plot_triptych(trip, header, stem)
        print(f"Wrote {stem}.pdf/.png from {path}")
    print("OUT_DIR=", OUT_DIR)


if __name__ == "__main__":
    main()
