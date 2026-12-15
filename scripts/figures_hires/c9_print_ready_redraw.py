#!/usr/bin/env python3
"""C9 print-ready Extended Data redraws (layout/fonts only).
Outputs ONLY under outputs/c9_print_ready/. Does not modify stored results.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr

REPO = Path("/gpfs/data/oermannlab/users/rd3571/ICARE_score_rev_stats")
OUT = REPO / "outputs/c9_print_ready"
ICARE_DEP = Path("/gpfs/data/oermannlab/users/rd3571/ICARE_score")
BASE = Path("/gpfs/data/oermannlab/users/rd3571")

PAGE_W = 7.0  # inches
MAX_H = 9.0
DPI = 600

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "axes.linewidth": 0.8,
})


def save_pair(fig: plt.Figure, stem: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{stem}.pdf"
    png = OUT / f"{stem}.png"
    # IMPORTANT: do not use bbox_inches=tight (that rescales page size)
    fig.savefig(pdf, dpi=DPI, format="pdf")
    fig.savefig(png, dpi=DPI, format="png")
    plt.close(fig)
    print(f"Wrote {pdf} and {png}; figsize={fig.get_size_inches() if False else 'saved'}")
    return pdf


def mad(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.nanmax(np.abs(a - b))) if a.size else 0.0


# ---------------------------------------------------------------------------
# A2 — RadPref correlation (from stored panel CSV + inter-rater recompute)
# ---------------------------------------------------------------------------
def redraw_a2() -> dict:
    csv_path = REPO / "outputs/radpref/panel_radpref_correlation.csv"
    if not csv_path.is_file():
        csv_path = ICARE_DEP / "outputs/radpref/panel_radpref_correlation.csv"
    df = pd.read_csv(csv_path)

    # metric order as in paper / original plot
    order = [
        "SembScore", "RadGraph", "BERTScore", "RaTEScore", "GREEN",
        "AlignScore", "CRIMSON", "ICARE (predefined)", "ICARE",
    ]
    display = {
        "SembScore": "SembScore",
        "RadGraph": "RadGraph",
        "BERTScore": "BERTScore",
        "RaTEScore": "RaTEScore",
        "GREEN": "GREEN",
        "AlignScore": "AlignScore",
        "CRIMSON": "CRIMSON",
        "ICARE (predefined)": "ICARE\n(predefined)",
        "ICARE": "ICARE",
    }
    raters = ["Rater 1", "Rater 2", "Rater 3", "Averaged"]

    # Inter-rater from same annotations as plot script
    RADPREF_CSV = BASE / "cxr_report_datasets/radpref/radpref_icare.csv"
    ANN_DIR = BASE / "CRIMSON/RadPref/radiologist_annotations"
    icare_csv = pd.read_csv(RADPREF_CSV)
    case_ids = icare_csv[icare_csv["candidate"] == "C1"]["case_id"].values
    rating_diffs = []
    for uid in [1, 2, 3]:
        ann = json.load(open(ANN_DIR / f"user_{uid}.json"))["annotations"]
        diffs = [ann[cid]["C1"]["rating"] - ann[cid]["C2"]["rating"] for cid in case_ids]
        rating_diffs.append(np.array(diffs, dtype=float))
    pairs = [(0, 1), (0, 2), (1, 2)]
    ir_k, ir_p = [], []
    for i, j in pairs:
        ir_k.append(float(kendalltau(rating_diffs[i], rating_diffs[j])[0]))
        ir_p.append(float(pearsonr(rating_diffs[i], rating_diffs[j])[0]))
    ir_k_mean, ir_p_mean = float(np.mean(ir_k)), float(np.mean(ir_p))

    # Paper averages (2 d.p.)
    paper_k = [0.55, 0.52, 0.49, 0.53, 0.60, 0.47, 0.68, 0.63, 0.58, 0.79]
    paper_p = [0.73, 0.69, 0.66, 0.68, 0.76, 0.64, 0.85, 0.81, 0.77, 0.88]
    avg_k, avg_p = [], []
    for m in order:
        sub = df[(df.metric == m) & (df.rater == "Averaged")].iloc[0]
        avg_k.append(float(sub.kendall_tau))
        avg_p.append(float(sub.pearson_r))
    avg_k.append(ir_k_mean)
    avg_p.append(ir_p_mean)
    # round to 2 d.p. for paper compare
    match_k = [round(x, 2) for x in avg_k] == paper_k
    match_p = [round(x, 2) for x in avg_p] == paper_p
    print("A2 averaged kendall rounded:", [round(x, 2) for x in avg_k], "match", match_k)
    print("A2 averaged pearson rounded:", [round(x, 2) for x in avg_p], "match", match_p)

    # Print-size fonts (pt at 7 in width)
    FS_TITLE, FS_Y, FS_TICK, FS_X, FS_VAL, FS_LEG = 9, 8, 7, 7, 6.5, 7

    DARK_RED = "#8B1A1A"
    IR_COLOR = "#707070"
    MARKERS = ["o", "s", "D", "*"]
    OFFSETS = [-0.27, -0.09, 0.09, 0.27]
    SIZES = [4.5, 4.5, 4.5, 7.0]
    IR_PAIR_MARKERS = ["o", "D", "^"]
    IR_PAIR_OFFSETS = [-0.27, -0.09, 0.09]
    IR_AVG_OFFSET = 0.27

    fig_h = min(MAX_H, 6.2)
    fig, axes = plt.subplots(2, 1, figsize=(PAGE_W, fig_h), sharex=True)
    fig.suptitle("Correlation with Radiologist Preferences (RadPref)",
                 fontsize=FS_TITLE, fontweight="bold", y=0.98)
    fig.subplots_adjust(hspace=0.18, bottom=0.28, top=0.92, left=0.10, right=0.98)

    YLIMS = {"kendall": (0.0, 0.98), "pearson": (0.0, 1.02)}
    n_metrics = len(order)

    for corr_key, ax in zip(["kendall", "pearson"], axes):
        ylabel = r"Kendall $\tau_b$" if corr_key == "kendall" else r"Pearson $r$"
        ax.set_ylabel(ylabel, fontsize=FS_Y, fontweight="bold", labelpad=4)
        ylo, yhi = YLIMS[corr_key]
        ax.set_ylim(ylo, yhi)
        ax.set_yticks(np.arange(0.0, yhi + 0.01, 0.2))
        ax.tick_params(axis="y", labelsize=FS_TICK, width=0.8, length=3)
        for lab in ax.get_yticklabels():
            lab.set_fontweight("bold")
        ax.grid(axis="y", alpha=0.35, linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        col = "kendall_tau" if corr_key == "kendall" else "pearson_r"
        lo_c = "kendall_lo" if corr_key == "kendall" else "pearson_lo"
        hi_c = "kendall_hi" if corr_key == "kendall" else "pearson_hi"

        for mi, m in enumerate(order):
            for ri, rname in enumerate(raters):
                row = df[(df.metric == m) & (df.rater == rname)]
                if row.empty:
                    continue
                r = row.iloc[0]
                val = float(r[col])
                xpos = mi + OFFSETS[ri]
                yerr = None
                y_top = val
                if pd.notna(r[lo_c]) and pd.notna(r[hi_c]):
                    lo, hi = float(r[lo_c]), float(r[hi_c])
                    yerr = [[val - lo], [hi - val]]
                    y_top = hi
                ax.errorbar(
                    xpos, val, yerr=yerr, fmt=MARKERS[ri], color=DARK_RED,
                    markersize=SIZES[ri], markeredgewidth=0.6,
                    markeredgecolor="white" if ri == 3 else DARK_RED,
                    capsize=2.5, capthick=0.8, elinewidth=0.8, zorder=2 + (ri == 3) * 2,
                )
                if ri == 3:
                    ax.text(xpos, y_top + 0.018, f"{val:.2f}", ha="center", va="bottom",
                            fontsize=FS_VAL, fontweight="bold", color=DARK_RED, zorder=5)

        ax.axvline(n_metrics - 0.5, color="black", linewidth=0.9)
        ir_vals = ir_k if corr_key == "kendall" else ir_p
        ir_x = n_metrics
        for val, marker, offset in zip(ir_vals, IR_PAIR_MARKERS, IR_PAIR_OFFSETS):
            ax.errorbar(ir_x + offset, val, fmt=marker, color=IR_COLOR,
                        markersize=4.5, markeredgewidth=0.6, zorder=3)
        ir_mean = float(np.mean(ir_vals))
        ax.errorbar(ir_x + IR_AVG_OFFSET, ir_mean, fmt="*", color=IR_COLOR,
                    markersize=7.5, markeredgewidth=0.6, markeredgecolor="white", zorder=4)
        ax.text(ir_x + IR_AVG_OFFSET, ir_mean + 0.03, f"{ir_mean:.2f}", ha="center",
                va="bottom", fontsize=FS_VAL, fontweight="bold", color=IR_COLOR, zorder=5)

    ax_xticks = list(range(n_metrics)) + [n_metrics]
    ax_xlabels = [display[m] for m in order] + ["Inter-rater"]
    for ax in axes:
        ax.set_xticks(ax_xticks)
        ax.set_xticklabels(ax_xlabels, fontsize=FS_X, fontweight="bold", rotation=45, ha="right")
        ax.tick_params(axis="x", labelsize=FS_X, width=0.8, length=3)
        ax.set_xlim(-0.65, n_metrics + 0.75)

    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=DARK_RED, markersize=6, label="Rater 1"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=DARK_RED, markersize=6, label="Rater 2"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=DARK_RED, markersize=6, label="Rater 3"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=DARK_RED, markersize=8, label="Averaged"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=IR_COLOR, markersize=6, label="R1 vs R2"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=IR_COLOR, markersize=6, label="R1 vs R3"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=IR_COLOR, markersize=6, label="R2 vs R3"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=IR_COLOR, markersize=8, label="Inter-rater (avg)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=4, framealpha=1.0, edgecolor="#aaaaaa", fontsize=FS_LEG,
               handlelength=1.4, columnspacing=1.0, labelspacing=0.4)

    save_pair(fig, "A02_radpref_corr")
    # save plotted averages for proof
    pd.DataFrame({
        "metric": order + ["Inter-rater"],
        "kendall_avg": avg_k,
        "pearson_avg": avg_p,
        "paper_kendall": paper_k,
        "paper_pearson": paper_p,
    }).to_csv(OUT / "A02_plotted_averages.csv", index=False)
    return {"match_k": match_k, "match_p": match_p, "avg_k": avg_k, "avg_p": avg_p}


# ---------------------------------------------------------------------------
# A4 — word-level perturbation 2×3 from plot_data.csv
# ---------------------------------------------------------------------------
def redraw_a4() -> dict:
    data = Path("/gpfs/data/oermannlab/users/rd3571/ICARE_score/outputs/IU_xray/plots/"
                "perturbation_word_level/model_seed_1/eval_seed_123/plot_data.csv")
    df = pd.read_csv(data)
    # identity vs old export: store series
    models = [
        ("mimic-cxr-findings-baseline-model_seed_1/eval_seed_123", "CheXpertPlus_MIMIC"),
        ("chexpert-mimic-cxr-findings-baseline-model_seed_1/eval_seed_123", "CheXpertPlus_Chex_MIMIC"),
        ("maira-2-model_seed_1/eval_seed_123", "MAIRA2"),
    ]
    rows = [("gt_ques", "Questions from GT reports"), ("gen_ques", "Questions from generated reports")]

    FS = dict(title=8, label=7.5, tick=7, legend=7)
    fig_h = min(MAX_H, 5.2)
    fig, axes = plt.subplots(2, 3, figsize=(PAGE_W, fig_h), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.28, wspace=0.12, left=0.08, right=0.98, top=0.90, bottom=0.18)

    plotted = []
    for ri, (qsrc, rtitle) in enumerate(rows):
        for ci, (mkey, mtitle) in enumerate(models):
            ax = axes[ri, ci]
            sub = df[(df.model == mkey) & (df.question_source == qsrc)].sort_values("perturbation_intensity")
            x = sub.perturbation_intensity.to_numpy(float)
            y = sub.agreement_percentage.to_numpy(float)
            # error bars from std if present (report-level mean_agreement path uses mean±std;
            # agreement_percentage is dataset-level series used in combined_plot)
            ax.plot(x, y, "-o", color="#1f77b4", markersize=3.0, linewidth=1.0)
            if ri == 0:
                ax.set_title(mtitle, fontsize=FS["title"], fontweight="bold", pad=4)
            if ci == 0:
                ax.set_ylabel("Agreement (%)", fontsize=FS["label"], fontweight="bold")
            if ri == 1:
                ax.set_xlabel("Perturbation intensity (%)", fontsize=FS["label"], fontweight="bold")
            ax.tick_params(labelsize=FS["tick"])
            ax.grid(True, alpha=0.3, linewidth=0.4)
            ax.set_xlim(-2, 102)
            # row label
            if ci == 0:
                ax.annotate(rtitle, xy=(0, 1.02), xycoords="axes fraction",
                            fontsize=7, fontweight="bold", ha="left", va="bottom")
            for xi, yi in zip(x, y):
                plotted.append({"row": qsrc, "model": mtitle, "intensity": xi, "agreement": yi})

    # shared legend
    handles = [Line2D([0], [0], color="#1f77b4", marker="o", markersize=4, label="Word-level agreement")]
    fig.legend(handles=handles, loc="lower center", ncol=1, fontsize=FS["legend"],
               bbox_to_anchor=(0.5, 0.02), frameon=True)
    fig.suptitle("Word-level controlled perturbation (IU X-ray)", fontsize=9, fontweight="bold")

    save_pair(fig, "A04_perturbation")
    pdf_df = pd.DataFrame(plotted)
    pdf_df.to_csv(OUT / "A04_plotted_values.csv", index=False)
    # compare to source
    chk = []
    for r in plotted:
        mkey = [k for k, t in models if t == r["model"]][0]
        src = df[(df.model == mkey) & (df.question_source == r["row"]) &
                 (df.perturbation_intensity == r["intensity"])].iloc[0]
        chk.append(abs(float(src.agreement_percentage) - r["agreement"]))
    print("A4 max abs diff vs plot_data.csv:", max(chk))
    return {"max_diff": max(chk)}


# ---------------------------------------------------------------------------
# A9 — combined RadPref (top) + ReXVal (bottom) score-gap triptych
# ---------------------------------------------------------------------------
def redraw_a9() -> dict:
    sys.path.insert(0, str(REPO / "scripts"))
    # reuse colours/order from run_exp3 without recomputing
    rp = pd.read_csv(REPO / "results/revision_r2/exp3/radpref_panel_triptych.csv")
    rx = pd.read_csv(REPO / "results/revision_r2/exp3/rexval_panel_triptych.csv")

    PLOT_ORDER = [
        "ICARE (2025)", "ICARE-Predefined (2025)", "BLEU-2 (2002)", "SembScore (2020)",
        "BERTScore (2019)", "GREEN (2024)", "1/RadCliQ-v1 (2022)", "RadGraph (2022)",
        "AlignScore (2023)", "CRIMSON (2026)",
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
    TITLE_FS, LABEL_FS, TICK_FS, LEGEND_FS, HDR_FS = 8, 7.5, 7, 6.5, 8

    def draw_row(axes_row, trip: pd.DataFrame, dataset: str):
        panels = [
            ("indecision", 'Indecision Rate\n("Can\'t Say" / Tied Ratings)', (0.0, 1.05)),
            ("alignment", "Doctor-Metric\nAlignment Rate", (0.0, 1.05)),
            ("misalignment", "Doctor-Metric\nMisalignment Rate", (0.0, 0.85)),
        ]
        # header bar on first axis
        axes_row[0].annotate(dataset, xy=(0.0, 1.12), xycoords="axes fraction",
                             fontsize=HDR_FS, fontweight="bold", color=HDR_BLUE,
                             ha="left", va="bottom")
        for ax, (key, title, ylim) in zip(axes_row, panels):
            for metric in PLOT_ORDER:
                sub = trip[trip.metric == metric].copy()
                # map Q labels to 1..5
                sub["qnum"] = sub.quintile.astype(str).str.replace("Q", "", regex=False).astype(int)
                sub = sub.sort_values("qnum")
                ax.plot(sub.qnum, sub[key], "-o", color=METRIC_COLORS[metric],
                        markersize=3.2, linewidth=1.0, label=metric)
            ax.set_xticks([1, 2, 3, 4, 5])
            ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"], fontsize=TICK_FS, fontweight="bold")
            ax.set_ylim(*ylim)
            ax.set_title(title, fontsize=TITLE_FS, fontweight="bold", pad=6)
            ax.tick_params(axis="y", labelsize=TICK_FS)
            ax.grid(True, alpha=0.3, linewidth=0.4)
            ax.set_xlabel("Score-gap quintile", fontsize=LABEL_FS - 0.5, fontweight="bold")
        axes_row[0].set_ylabel("Proportion of samples", fontsize=LABEL_FS, fontweight="bold")

    fig_h = min(MAX_H, 7.8)
    fig, axes = plt.subplots(2, 3, figsize=(PAGE_W, fig_h))
    fig.subplots_adjust(hspace=0.42, wspace=0.22, left=0.09, right=0.98, top=0.93, bottom=0.16)
    draw_row(axes[0], rp, "RadPref")
    draw_row(axes[1], rx, "ReXVal")

    handles = [Line2D([0], [0], color=METRIC_COLORS[m], marker="o", markersize=4, label=m)
               for m in PLOT_ORDER]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=3, fontsize=LEGEND_FS, frameon=True, columnspacing=0.8, handlelength=1.5)
    fig.suptitle("Score-gap quintiles: indecision / alignment / misalignment",
                 fontsize=9, fontweight="bold")
    save_pair(fig, "A09_score_gap")

    # value checks vs paper (ICARE Q1→Q5)
    def series(df, key):
        s = df[df.metric == "ICARE (2025)"].sort_values("quintile")
        return s[key].to_numpy(float)

    rp_ind, rp_al = series(rp, "indecision"), series(rp, "alignment")
    rx_ind, rx_al = series(rx, "indecision"), series(rx, "alignment")
    paper = {
        "rp_ind": (0.43, 0.12), "rp_al": (0.38, 0.88),
        "rx_ind": (0.87, 0.24), "rx_al": (0.09, 0.63),
    }
    checks = {
        "rp_ind": (round(rp_ind[0], 2), round(rp_ind[-1], 2)),
        "rp_al": (round(rp_al[0], 2), round(rp_al[-1], 2)),
        "rx_ind": (round(rx_ind[0], 2), round(rx_ind[-1], 2)),
        "rx_al": (round(rx_al[0], 2), round(rx_al[-1], 2)),
    }
    print("A9 ICARE Q1→Q5 rounded:", checks, "paper:", paper)
    match = checks == paper
    # also dump full tables for identity
    rp.to_csv(OUT / "A09_radpref_panel.csv", index=False)
    rx.to_csv(OUT / "A09_rexval_panel.csv", index=False)
    return {"match": match, "checks": checks}


# ---------------------------------------------------------------------------
# A10 / A11 — import plotting from polished bump scripts with print figsize
# ---------------------------------------------------------------------------
def _load_mod(path: Path, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def redraw_a10_a11():
    """Rebuild A10/A11 at page width using stored Exp4/Exp5 values via bump scripts'
    data builders, but with print-size figure geometry.
    """
    # Use bump3 for B (A10) and fullpage for A (A11) as starting code, patched inline.
    bump3 = REPO / "scripts/figures_hires/reexport_supp_ab_fonts_bump3.py"
    fulla = REPO / "scripts/figures_hires/reexport_supp_ab_figA_fullpage.py"
    # Prefer bump3 if present else bump2
    src_b = bump3 if bump3.is_file() else REPO / "scripts/figures_hires/reexport_supp_ab_fonts_bump2.py"
    src_a = fulla if fulla.is_file() else REPO / "scripts/figures_hires/reexport_supp_ab_fonts_bump2.py"
    mod_b = _load_mod(src_b, "c9_b")
    mod_a = _load_mod(src_a, "c9_a")
    mod_b.setup_style()
    mod_a.setup_style()

    # ---- A11 seed consistency ----
    # Monkeypatch save + figsize inside a local rebuild
    exp5 = REPO / "results/revision_r2/exp5"
    names20 = mod_a.load_names(REPO / "results/revision_r2/exp4", 20)
    summ = pd.read_csv(exp5 / "model_seeds_all" / "across_seed_summary.csv")
    pooled = mod_a.pooled_n_gt_exp5(exp5)
    summ = summ.merge(pooled, on=["Model", "Cluster"], how="left")

    # Print-size fonts
    FS_TITLE, FS_XY, FS_TICK, FS_TAB, FS_LEG, FS_ID, FS_CORR = 8, 7.5, 7, 7, 7, 6, 6.5
    fig_h = min(MAX_H, 8.5)
    fig = plt.figure(figsize=(PAGE_W, fig_h))
    gs = GridSpec(4, 2, figure=fig, width_ratios=[1.45, 1.15], height_ratios=[1, 1, 1, 0.09],
                  hspace=0.38, wspace=0.18, left=0.10, right=0.98, top=0.96, bottom=0.04)
    letters = ["a", "b", "c"]
    source_rows = []
    old_ref = pd.read_csv(REPO / "outputs/hires_figA_fullpage/SuppFigA_plotted_values.csv")

    for idx, model in enumerate(mod_a.MODEL_ORDER):
        ax = fig.add_subplot(gs[idx, 0])
        sub = summ[summ.Model == model].copy()
        xs = sub.GEN_mean.to_numpy(dtype=float)
        ys = sub.GT_mean.to_numpy(dtype=float)
        labs = [int(c) for c in sub.Cluster]
        cnt = sub.pooled_n_gt.fillna(sub.mean_n_gt).to_numpy(dtype=float)
        colors = [mod_a.side_color(mod_a.side_of_diagonal(g, e)) for g, e in zip(ys, xs)]
        for _, r in sub.iterrows():
            side = mod_a.side_of_diagonal(r.GT_mean, r.GEN_mean)
            ax.errorbar(r.GEN_mean, r.GT_mean, xerr=r.GEN_sd, yerr=r.GT_sd, fmt="none",
                        ecolor=mod_a.side_color(side), elinewidth=0.6, capsize=1.0, alpha=0.85, zorder=2)
            source_rows.append({
                "panel": letters[idx], "model": mod_a.display(model), "cluster_id": int(r.Cluster),
                "ICARE_GEN_mean": r.GEN_mean, "ICARE_GT_mean": r.GT_mean,
            })
        # scatter with Fig4 sizes scaled down for print
        sizes = mod_a.fig4_point_sizes(cnt)
        # scale marker areas for small canvas (keep relative sizes)
        sizes = np.asarray(sizes, dtype=float) * (7.0 / 24.0)
        ax.scatter(xs, ys, s=sizes, c=colors, alpha=0.85, edgecolors="none", zorder=3)
        # ID labels ≥6pt
        for x, y, lab in zip(xs, ys, labs):
            ax.annotate(str(lab), (x, y), textcoords="offset points", xytext=(3, 3),
                        fontsize=FS_ID, fontweight="bold", zorder=4)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.7, zorder=1)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3, lw=0.4)
        ax.tick_params(labelsize=FS_TICK)
        ax.set_xlabel("ICARE-GEN", fontsize=FS_XY, fontweight="bold")
        ax.set_ylabel("ICARE-GT", fontsize=FS_XY, fontweight="bold")
        ax.set_title(mod_a.display(model), fontsize=FS_TITLE, fontweight="bold", pad=6)
        ax.text(-0.12, 1.02, f"({letters[idx]})", transform=ax.transAxes,
                fontsize=8, fontweight="bold", va="bottom")
        # correlation box
        r = float(np.corrcoef(xs, ys)[0, 1])
        ax.text(0.03, 0.97, f"r = {r:.3f}", transform=ax.transAxes, fontsize=FS_CORR,
                fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F5DEB3", edgecolor="0.5", alpha=0.9))

    # table
    ax_t = fig.add_subplot(gs[0:3, 1])
    ax_t.axis("off")
    ax_t.text(-0.02, 1.02, "(d)", fontsize=8, fontweight="bold", transform=ax_t.transAxes)
    table_data = [[str(i), names20.get(i, "")] for i in range(20)]
    table = ax_t.table(cellText=table_data, colLabels=["ID", "Cluster Name"],
                       loc="center", cellLoc="left", bbox=[0.0, 0.0, 1.0, 0.98],
                       colWidths=[0.18, 0.82])
    table.auto_set_font_size(False)
    table.set_fontsize(FS_TAB)
    table.scale(1.0, 1.15)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold", fontsize=FS_TAB)
            cell.set_facecolor("#E6E6E6")
            if col == 0:
                cell.get_text().set_text("Cluster ID")
        else:
            cell.set_text_props(weight="bold", fontsize=FS_TAB)

    leg_ax = fig.add_subplot(gs[3, :])
    leg_ax.axis("off")
    handles = [
        Patch(facecolor="#d62728", label="Below diagonal (ICARE-GT < ICARE-GEN)"),
        Patch(facecolor="#1f77b4", label="Above diagonal (ICARE-GT > ICARE-GEN)"),
        Line2D([0], [0], color="0.25", lw=1.0, label="Error bars: SD across 5 eval seeds"),
    ]
    leg_ax.legend(handles=handles, loc="center", ncol=3, frameon=False, fontsize=FS_LEG)
    save_pair(fig, "A11_seed_consistency")
    src = pd.DataFrame(source_rows)
    src.to_csv(OUT / "A11_plotted_values.csv", index=False)
    # identity vs polished
    a = src.sort_values(["panel", "cluster_id"]).reset_index(drop=True)
    ref = old_ref.sort_values(["panel", "cluster_id"]).reset_index(drop=True)
    dgen = mad(a.ICARE_GEN_mean, ref.ICARE_GEN_mean)
    dgt = mad(a.ICARE_GT_mean, ref.ICARE_GT_mean)
    print(f"A11 value diffs vs hires_figA_fullpage: GEN={dgen} GT={dgt}")

    # correlations
    cors = {}
    for panel, g in a.groupby("panel"):
        cors[panel] = float(np.corrcoef(g.ICARE_GEN_mean, g.ICARE_GT_mean)[0, 1])
    print("A11 correlations:", {k: round(v, 3) for k, v in cors.items()})

    # ---- A10 K sensitivity ----
    exp4 = REPO / "results/revision_r2/exp4"
    metrics = mod_b.build_exp4_metrics(exp4)
    names20b = mod_b.load_names(exp4, 20)
    scores_by_k = {k: mod_b.load_scores(exp4, k) for k in mod_b.KS_GRID}
    old_b = pd.read_csv(REPO / "outputs/hires_fonts_bump3/SuppFigB_plotted_values.csv")

    nrows, ncols = len(mod_b.KS_GRID), len(mod_b.MODEL_ORDER)
    # height: keep readable panels
    fig_h = min(MAX_H, 8.8)
    fig = plt.figure(figsize=(PAGE_W, fig_h))
    gs = GridSpec(nrows, ncols, figure=fig, hspace=0.35, wspace=0.22,
                  left=0.10, right=0.99, top=0.94, bottom=0.03)
    fig.legend(handles=[
        Patch(facecolor="#d62728", label="Below diagonal (ICARE-GT < ICARE-GEN)"),
        Patch(facecolor="#1f77b4", label="Above diagonal (ICARE-GT > ICARE-GEN)"),
    ], loc="upper center", bbox_to_anchor=(0.55, 0.995), ncol=2, frameon=True, fontsize=7)

    source_rows = []
    overlaps = []
    for ri, k in enumerate(mod_b.KS_GRID):
        sk = scores_by_k[k]
        for ci, model in enumerate(mod_b.MODEL_ORDER):
            ax = fig.add_subplot(gs[ri, ci])
            sub = sk[sk.Model == model].copy() if "Model" in sk.columns else sk[sk.model == model].copy()
            # standardize column names used in bump scripts
            if "GEN" in sub.columns:
                xs = sub.GEN.to_numpy(float); ys = sub.GT.to_numpy(float)
                labs = [int(c) for c in sub.Cluster]
                n_gt = sub.n_gt.to_numpy(float) if "n_gt" in sub.columns else np.ones(len(sub))
            else:
                xs = sub.ICARE_GEN.to_numpy(float); ys = sub.ICARE_GT.to_numpy(float)
                labs = [int(c) for c in sub.cluster_id]
                n_gt = sub.n_gt.to_numpy(float)
            colors = [mod_b.side_color(mod_b.side_of_diagonal(g, e)) for g, e in zip(ys, xs)]
            sizes = np.asarray(mod_b.fig4_point_sizes(n_gt), dtype=float) * (7.0 / 14.4)
            ax.scatter(xs, ys, s=sizes, c=colors, alpha=0.85, edgecolors="none", zorder=3)
            ax.plot([0, 1], [0, 1], "k--", lw=0.7, alpha=0.7, zorder=1)
            # labels with simple overlap nudge
            positions = list(zip(xs, ys, labs))
            for x, y, lab in positions:
                ax.annotate(str(lab), (x, y), textcoords="offset points", xytext=(2, 2),
                            fontsize=6, fontweight="bold", zorder=4)
            # crude overlap detect in display coords
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    dx = positions[i][0] - positions[j][0]
                    dy = positions[i][1] - positions[j][1]
                    if (dx * dx + dy * dy) ** 0.5 < 0.04:
                        overlaps.append(f"K={k} {mod_b.display(model)}: {positions[i][2]}~{positions[j][2]}")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, alpha=0.25, lw=0.4)
            ax.tick_params(labelsize=6)
            if ri == 0:
                ax.set_title(mod_b.display(model), fontsize=7.5, fontweight="bold", pad=4)
            if ci == 0:
                ax.set_ylabel("ICARE-GT", fontsize=7, fontweight="bold")
                ax.text(-0.38, 0.5, f"K = {k}", transform=ax.transAxes, fontsize=8,
                        fontweight="bold", va="center", ha="center", rotation=90, clip_on=False)
            if ri == nrows - 1:
                ax.set_xlabel("ICARE-GEN", fontsize=7, fontweight="bold")
            # correlation
            mask = np.isfinite(xs) & np.isfinite(ys)
            r = float(np.corrcoef(xs[mask], ys[mask])[0, 1]) if mask.sum() > 2 else float("nan")
            ax.text(0.03, 0.97, f"r={r:.3f}", transform=ax.transAxes, fontsize=6, fontweight="bold",
                    va="top", bbox=dict(boxstyle="round,pad=0.2", fc="#F5DEB3", ec="0.5", alpha=0.9))
            for x, y, lab, ng in zip(xs, ys, labs, n_gt):
                side = mod_b.side_of_diagonal(y, x)
                source_rows.append({
                    "K": k, "model": mod_b.display(model), "cluster_id": int(lab),
                    "ICARE_GEN": float(x), "ICARE_GT": float(y), "n_gt": float(ng),
                    "side_of_diagonal": side, "pearson_r_panel": r,
                })

    save_pair(fig, "A10_k_sensitivity")
    srcb = pd.DataFrame(source_rows)
    srcb.to_csv(OUT / "A10_plotted_values.csv", index=False)
    # align with bump3 values
    b = srcb.sort_values(["K", "model", "cluster_id"]).reset_index(drop=True)
    refb = old_b.sort_values(["K", "model", "cluster_id"]).reset_index(drop=True)
    # model name may differ — map
    if not b.model.equals(refb.model):
        # try merge on K, cluster_id and GEN
        merged = b.merge(refb, on=["K", "cluster_id"], suffixes=("_new", "_old"))
        dgen = mad(merged.ICARE_GEN_new, merged.ICARE_GEN_old)
        dgt = mad(merged.ICARE_GT_new, merged.ICARE_GT_old)
    else:
        dgen = mad(b.ICARE_GEN, refb.ICARE_GEN)
        dgt = mad(b.ICARE_GT, refb.ICARE_GT)
    print(f"A10 value diffs vs bump3: GEN={dgen} GT={dgt}")
    print(f"A10 near-overlaps (dist<0.04): {len(overlaps)}")
    (OUT / "A10_label_overlaps.txt").write_text("\n".join(overlaps[:200]) + f"\nTOTAL={len(overlaps)}\n")

    # panel correlations vs paper
    paper = {
        ("CheXpertPlus_MIMIC", 10): 0.870, ("CheXpertPlus_MIMIC", 15): 0.563,
        ("CheXpertPlus_MIMIC", 20): 0.597, ("CheXpertPlus_MIMIC", 25): 0.647,
        ("CheXpertPlus_MIMIC", 30): 0.578,
        ("CheXpertPlus_Chex_MIMIC", 10): 0.930, ("CheXpertPlus_Chex_MIMIC", 15): 0.916,
        ("CheXpertPlus_Chex_MIMIC", 20): 0.898, ("CheXpertPlus_Chex_MIMIC", 25): 0.778,
        ("CheXpertPlus_Chex_MIMIC", 30): 0.770,
        ("MAIRA2", 10): 0.913, ("MAIRA2", 15): 0.953, ("MAIRA2", 20): 0.946,
        ("MAIRA2", 25): 0.904, ("MAIRA2", 30): 0.936,
    }
    got = {}
    for (model, k), g in srcb.groupby(["model", "K"]):
        r = float(g.pearson_r_panel.iloc[0])
        got[(model, int(k))] = round(r, 3)
    mism = {k: (got.get(k), v) for k, v in paper.items() if got.get(k) != v}
    print("A10 paper corr mismatches:", mism)

    return {"a11_dgen": dgen if False else None}


def measure_pdfs():
    try:
        import pdfplumber
    except ImportError:
        print("pdfplumber not installed; trying pypdf page size only")
        from pypdf import PdfReader
        rows = []
        for stem in ["A02_radpref_corr", "A04_perturbation", "A09_score_gap",
                     "A10_k_sensitivity", "A11_seed_consistency"]:
            p = OUT / f"{stem}.pdf"
            r = PdfReader(str(p))
            box = r.pages[0].mediabox
            w_in = float(box.width) / 72.0
            h_in = float(box.height) / 72.0
            rows.append({"file": stem, "width_in": w_in, "height_in": h_in, "min_font_pt": None})
            print(f"{stem}: page={w_in:.3f}x{h_in:.3f} in")
        pd.DataFrame(rows).to_csv(OUT / "pdf_measurements.csv", index=False)
        return rows

    rows = []
    for stem in ["A02_radpref_corr", "A04_perturbation", "A09_score_gap",
                 "A10_k_sensitivity", "A11_seed_consistency"]:
        p = OUT / f"{stem}.pdf"
        with pdfplumber.open(p) as pdf:
            page = pdf.pages[0]
            w_in = page.width / 72.0
            h_in = page.height / 72.0
            chars = page.chars or []
            sizes = [c.get("size", 0) for c in chars if c.get("size")]
            min_fs = min(sizes) if sizes else None
            rows.append({"file": stem, "width_in": w_in, "height_in": h_in,
                         "min_font_pt": min_fs, "n_chars": len(chars)})
            print(f"{stem}: page={w_in:.3f}x{h_in:.3f} in min_font={min_fs}")
    pd.DataFrame(rows).to_csv(OUT / "pdf_measurements.csv", index=False)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== A2 ==="); a2 = redraw_a2()
    print("=== A4 ==="); a4 = redraw_a4()
    print("=== A9 ==="); a9 = redraw_a9()
    print("=== A10/A11 ==="); redraw_a10_a11()
    print("=== MEASURE ==="); measure_pdfs()
    print("DONE")


if __name__ == "__main__":
    main()
