#!/usr/bin/env python3
"""Extended Data Fig. A2/A4 PDFs from frozen CSVs; tight vector PDF + 600 dpi PNG.

Writes only to ``outputs/figures/extended_a2_a4/``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/figures/extended_a2_a4"
RADPREF_FROZEN = REPO / "data/processed/results/radpref"
PAD = 0.02
DPI = 600
N_BOOT = 2000
_RNG = np.random.default_rng(42)

PANEL_METRIC_ORDER = [
    ("SembScore", "SembScore"),
    ("RadGraph", "RadGraph"),
    ("BERTScore", "BERTScore"),
    ("RaTEScore", "RaTEScore"),
    ("GREEN", "GREEN"),
    ("AlignScore", "AlignScore"),
    ("CRIMSON", "CRIMSON"),
    ("ICARE (predefined)", "ICARE\n(predefined)"),
    ("ICARE", "ICARE"),
]
RATER_ORDER = ["Rater 1", "Rater 2", "Rater 3", "Averaged"]

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_tight(fig, stem: str):
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{stem}.pdf"
    png = OUT / f"{stem}.png"
    fig.savefig(pdf, dpi=DPI, bbox_inches="tight", pad_inches=PAD, format="pdf")
    fig.savefig(png, dpi=DPI, bbox_inches="tight", pad_inches=PAD, format="png")
    plt.close(fig)
    print(f"saved {stem} pdf={pdf.stat().st_size} png={png.stat().st_size}")
    return pdf, png


# --------------------- A2 ---------------------
def _bootstrap_ci(x, y, stat_fn, n=N_BOOT):
    idx = np.arange(len(x))
    boots = []
    for _ in range(n):
        s = _RNG.choice(idx, size=len(idx), replace=True)
        boots.append(stat_fn(x[s], y[s]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def _paper_from_panel(panel: pd.DataFrame) -> dict:
    paper: dict = {}
    for panel_name, display_name in PANEL_METRIC_ORDER:
        sub = panel[panel["metric"] == panel_name]
        kendall, pearson, k_ci, p_ci = [], [], [], []
        for rater in RATER_ORDER:
            row = sub[sub["rater"] == rater].iloc[0]
            kendall.append(float(row["kendall_tau"]))
            pearson.append(float(row["pearson_r"]))
            kl, kh = row["kendall_lo"], row["kendall_hi"]
            pl, ph = row["pearson_lo"], row["pearson_hi"]
            k_ci.append(
                (float(kl), float(kh))
                if pd.notna(kl) and pd.notna(kh) and str(kl) != ""
                else None
            )
            p_ci.append(
                (float(pl), float(ph))
                if pd.notna(pl) and pd.notna(ph) and str(pl) != ""
                else None
            )
        entry = {"kendall": kendall, "pearson": pearson}
        if any(c is not None for c in k_ci):
            entry["kendall_ci"] = [
                c if c is not None else (kendall[i], kendall[i]) for i, c in enumerate(k_ci)
            ]
        if any(c is not None for c in p_ci):
            entry["pearson_ci"] = [
                c if c is not None else (pearson[i], pearson[i]) for i, c in enumerate(p_ci)
            ]
        paper[display_name] = entry
    return paper


def _interrater_from_case_aligned(case_path: Path) -> dict:
    cases = pd.read_csv(case_path)
    rating_diffs = [cases[f"rater_{i}"].to_numpy(dtype=float) for i in (1, 2, 3)]
    pairs = [(0, 1), (0, 2), (1, 2)]
    ir_kendall, ir_pearson, ir_k_ci, ir_p_ci = [], [], [], []
    for i, j in pairs:
        tau = float(kendalltau(rating_diffs[i], rating_diffs[j])[0])
        r = float(pearsonr(rating_diffs[i], rating_diffs[j])[0])
        ir_kendall.append(tau)
        ir_pearson.append(r)
        ir_k_ci.append(
            _bootstrap_ci(
                rating_diffs[i], rating_diffs[j], lambda a, b: kendalltau(a, b)[0]
            )
        )
        ir_p_ci.append(
            _bootstrap_ci(rating_diffs[i], rating_diffs[j], lambda a, b: pearsonr(a, b)[0])
        )
    return {
        "kendall": ir_kendall,
        "pearson": ir_pearson,
        "kendall_ci": ir_k_ci,
        "pearson_ci": ir_p_ci,
    }


def _render_radpref_correlation_figure(paper: dict, interrater: dict) -> None:
    """Same layout as plot_radpref_correlation.py Figure 1."""
    DARK_RED = "#8B1A1A"
    IR_COLOR = "#707070"
    AVG_IDX = 3
    MARKERS = ["o", "s", "D", "*"]
    OFFSETS = [-0.27, -0.09, 0.09, 0.27]
    SIZES = [14, 14, 14, 22]
    ZORDERS = [2, 2, 2, 4]
    IR_PAIR_MARKERS = ["o", "D", "^"]
    IR_PAIR_OFFSETS = [-0.27, -0.09, 0.09]
    IR_AVG_OFFSET = 0.27
    IR_PAIR_SIZE = 14
    IR_AVG_SIZE = 22
    FS_TITLE = 32
    FS_YLABEL = 28
    FS_TICK = 24
    FS_XLABEL = 22
    FS_VALUE_AVG = 20
    FS_LEGEND = 22

    metric_names = list(paper.keys())
    n_metrics = len(metric_names)
    YLIMS = {"kendall": (0.0, 0.98), "pearson": (0.0, 1.02)}

    fig, axes = plt.subplots(2, 1, figsize=(28, 14), sharex=True)
    fig.suptitle(
        "Correlation with Radiologist Preferences (RadPref)",
        fontsize=FS_TITLE,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(hspace=0.16, bottom=0.36, top=0.94)

    for corr_key, ax in zip(["kendall", "pearson"], axes):
        ylabel = "Kendall $\\tau_b$" if corr_key == "kendall" else "Pearson $r$"
        ax.set_ylabel(ylabel, fontsize=FS_YLABEL, fontweight="bold", labelpad=14)
        ylo, yhi = YLIMS[corr_key]
        ax.set_ylim(ylo, yhi)
        ax.set_yticks(np.arange(0.0, yhi + 0.01, 0.2))
        ax.tick_params(axis="y", labelsize=FS_TICK, width=1.5, length=6)
        for label in ax.get_yticklabels():
            label.set_fontweight("bold")
        ax.grid(axis="y", alpha=0.35, linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for mi, mname in enumerate(metric_names):
            vals = paper[mname][corr_key]
            ci_key = f"{corr_key}_ci"
            ci = paper[mname].get(ci_key)

            for ri, (val, marker, offset, ms, zord) in enumerate(
                zip(vals, MARKERS, OFFSETS, SIZES, ZORDERS)
            ):
                xpos = mi + offset
                yerr = None
                y_top = val
                if ci is not None:
                    lo, hi = ci[ri]
                    yerr = [[val - lo], [hi - val]]
                    y_top = hi
                ax.errorbar(
                    xpos,
                    val,
                    yerr=yerr,
                    fmt=marker,
                    color=DARK_RED,
                    markersize=ms,
                    markeredgewidth=1.0,
                    markeredgecolor="white" if ri == AVG_IDX else DARK_RED,
                    capsize=7,
                    capthick=2.0,
                    elinewidth=2.0,
                    zorder=zord,
                )
                if ri == AVG_IDX:
                    ax.text(
                        xpos,
                        y_top + 0.018,
                        f"{val:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=FS_VALUE_AVG,
                        fontweight="bold",
                        color=DARK_RED,
                        zorder=5,
                    )

        ax.axvline(n_metrics - 0.5, color="black", linewidth=1.5)
        ir_x = n_metrics
        ir_vals = interrater[corr_key]
        ir_cis = interrater[f"{corr_key}_ci"]
        for val, ci, marker, offset in zip(
            ir_vals, ir_cis, IR_PAIR_MARKERS, IR_PAIR_OFFSETS
        ):
            lo, hi = ci
            ax.errorbar(
                ir_x + offset,
                val,
                yerr=[[val - lo], [hi - val]],
                fmt=marker,
                color=IR_COLOR,
                markersize=IR_PAIR_SIZE,
                markeredgewidth=1.0,
                capsize=7,
                capthick=2.0,
                elinewidth=2.0,
                zorder=3,
            )
        ir_mean = float(np.mean(ir_vals))
        ir_lo = float(np.mean([c[0] for c in ir_cis]))
        ir_hi = float(np.mean([c[1] for c in ir_cis]))
        ax.errorbar(
            ir_x + IR_AVG_OFFSET,
            ir_mean,
            yerr=[[ir_mean - ir_lo], [ir_hi - ir_mean]],
            fmt="*",
            color=IR_COLOR,
            markersize=IR_AVG_SIZE,
            markeredgewidth=1.0,
            markeredgecolor="white",
            capsize=7,
            capthick=2.0,
            elinewidth=2.0,
            zorder=4,
        )
        ax.text(
            ir_x + IR_AVG_OFFSET,
            ir_hi + 0.018,
            f"{ir_mean:.2f}",
            ha="center",
            va="bottom",
            fontsize=FS_VALUE_AVG,
            fontweight="bold",
            color=IR_COLOR,
            zorder=5,
        )

    ax_xticks = list(range(n_metrics)) + [n_metrics]
    ax_xlabels = metric_names + ["Inter-rater"]
    for ax in axes:
        ax.set_xticks(ax_xticks)
        ax.set_xticklabels(
            ax_xlabels, fontsize=FS_XLABEL, fontweight="bold", rotation=45, ha="right"
        )
        ax.tick_params(axis="x", labelsize=FS_XLABEL, width=1.5, length=6)
        ax.set_xlim(-0.65, n_metrics + 0.75)

    legend_elements = [
        plt.Line2D(
            [0], [0], marker="o", color="w", markerfacecolor=DARK_RED, markersize=16, label="Rater 1"
        ),
        plt.Line2D(
            [0], [0], marker="s", color="w", markerfacecolor=DARK_RED, markersize=16, label="Rater 2"
        ),
        plt.Line2D(
            [0], [0], marker="D", color="w", markerfacecolor=DARK_RED, markersize=16, label="Rater 3"
        ),
        plt.Line2D(
            [0], [0], marker="*", color="w", markerfacecolor=DARK_RED, markersize=22, label="Averaged"
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=IR_COLOR,
            markersize=16,
            label="Rater 1 vs Rater 2",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor=IR_COLOR,
            markersize=16,
            label="Rater 1 vs Rater 3",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="^",
            color="w",
            markerfacecolor=IR_COLOR,
            markersize=16,
            label="Rater 2 vs Rater 3",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="*",
            color="w",
            markerfacecolor=IR_COLOR,
            markersize=22,
            markeredgecolor=IR_COLOR,
            label="Inter-rater (averaged)",
        ),
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=4,
        framealpha=1.0,
        edgecolor="#aaaaaa",
        handlelength=1.8,
        handletextpad=1.0,
        columnspacing=2.2,
        labelspacing=1.4,
        borderpad=0.8,
        prop={"size": FS_LEGEND, "weight": "bold"},
    )

    OUT.mkdir(parents=True, exist_ok=True)
    out_png = OUT / "radpref_correlation_with_icare.png"
    out_pdf = OUT / "radpref_correlation_with_icare.pdf"
    plt.savefig(out_png, dpi=DPI, bbox_inches="tight", pad_inches=PAD)
    plt.savefig(out_pdf, dpi=DPI, bbox_inches="tight", pad_inches=PAD)
    plt.close()


def export_a2_frozen():
    panel_path = RADPREF_FROZEN / "panel_radpref_correlation.csv"
    case_path = RADPREF_FROZEN / "radpref_case_aligned_inputs.csv"
    panel = pd.read_csv(panel_path)
    paper = _paper_from_panel(panel)
    interrater = _interrater_from_case_aligned(case_path)
    _render_radpref_correlation_figure(paper, interrater)
    print("A2 from frozen data under", RADPREF_FROZEN)


def export_a2_live():
    """Regenerate Figure 1 from external mcqa_eval when ICARE_DATA_ROOT is set."""
    src = REPO / "scripts/radpref_data/plot_radpref_correlation.py"
    text = src.read_text()
    text2 = text.replace(
        'OUT_DIR = REPO / "outputs/radpref"',
        f'OUT_DIR = Path(r"{OUT}")',
    )
    text2 = text2.replace("pad_inches=0.3", f"pad_inches={PAD}")
    marker = "# ===========================================================================\n# Figure 2 & 3 — Forest plots"
    if marker in text2:
        text2 = text2.split(marker)[0] + "\nprint('A2 correlation export done')\n"
    tmp = OUT / "_tmp_a2_export.py"
    tmp.write_text(text2)
    ns = {"__name__": "__main__", "__file__": str(tmp)}
    exec(compile(text2, str(tmp), "exec"), ns)
    print("A2 from live RadPref outputs (ICARE_DATA_ROOT set)")


def export_a2():
    panel_csv = RADPREF_FROZEN / "panel_radpref_correlation.csv"
    old_hash = sha256(panel_csv) if panel_csv.is_file() else None
    print("A2 old panel CSV hash", old_hash)
    if os.environ.get("ICARE_DATA_ROOT"):
        export_a2_live()
    else:
        export_a2_frozen()
    src_pdf = OUT / "radpref_correlation_with_icare.pdf"
    src_png = OUT / "radpref_correlation_with_icare.png"
    if src_pdf.is_file():
        src_pdf.replace(OUT / "A02_radpref_corr.pdf")
        src_png.replace(OUT / "A02_radpref_corr.png")
    pd.read_csv(panel_csv).to_csv(OUT / "A02_panel_radpref_correlation.csv", index=False)
    print("A2 panel CSV copied from frozen processed results")
    return {"panel_csv_hash": old_hash}


# --------------------- A4 2x3 composite ---------------------
def export_a4():
    """Rebuild paper A4: 2 rows (dataset-level, report-level) x 3 models, original styling."""
    # Import data collectors from original module without running main
    spec = importlib.util.spec_from_file_location(
        "pert", REPO / "src/plot_agreement_with_perturbation_stats.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    base_dir = str(REPO / "data/processed/results/iuxray")
    perturbation_type = "word"
    model_seed, eval_seed = 1, 123
    models = {
        "mimic-cxr-findings-baseline": "CheXpertPlus MIMIC",
        "chexpert-mimic-cxr-findings-baseline": "CheXpertPlus CheX MIMIC",
        "maira-2": "MAIRA-2",
    }
    order = list(models.keys())
    data_dict = {}
    for model in order:
        seed = f"model_seed_{model_seed}/eval_seed_{eval_seed}"
        model_name = f"{model}-{seed}"
        gt_base_path = os.path.join(
            base_dir,
            model,
            seed,
            f"shuffled_ans_choices_data/gt_reports_as_ref/mcqa_eval_perturbed_gen_reports_{perturbation_type}_level",
        )
        gt_zero_path = os.path.join(
            base_dir,
            model,
            seed,
            "shuffled_ans_choices_data/gt_reports_as_ref/mcqa_eval/mcq_eval_dataset_level_agreement_stats.csv",
        )
        gen_base_path = os.path.join(
            base_dir,
            model,
            seed,
            f"shuffled_ans_choices_data/gen_reports_as_ref/mcqa_eval_perturbed_gt_reports_{perturbation_type}_level",
        )
        gen_zero_path = os.path.join(
            base_dir,
            model,
            seed,
            "shuffled_ans_choices_data/gen_reports_as_ref/mcqa_eval/mcq_eval_dataset_level_agreement_stats.csv",
        )
        gt_data = mod.collect_agreement_data(gt_base_path, gt_zero_path)
        gen_data = mod.collect_agreement_data(gen_base_path, gen_zero_path)
        gt_report = mod.collect_report_level_data(
            gt_base_path,
            gt_zero_path.replace(
                "dataset_level_agreement_stats", "report_level_stats_aggregated"
            ),
        )
        gen_report = mod.collect_report_level_data(
            gen_base_path,
            gen_zero_path.replace(
                "dataset_level_agreement_stats", "report_level_stats_aggregated"
            ),
        )
        data_dict[model] = {
            "gt_ques": gt_data,
            "gen_ques": gen_data,
            "gt_ques_report": gt_report,
            "gen_ques_report": gen_report,
            "title": models[model],
        }

    # Compare to stored plot_data.csv
    plot_csv = Path(
        f"{base_dir}/plots/perturbation_word_level/model_seed_{model_seed}/eval_seed_{eval_seed}/plot_data.csv"
    )
    old = pd.read_csv(plot_csv)
    rows = []
    max_diff = 0.0
    for model in order:
        key = f"{model}-model_seed_{model_seed}/eval_seed_{eval_seed}"
        gt_x, gt_y = data_dict[model]["gt_ques"]
        gen_x, gen_y = data_dict[model]["gen_ques"]
        for src, xs, ys in [("gt_ques", gt_x, gt_y), ("gen_ques", gen_x, gen_y)]:
            for x, y in zip(xs, ys):
                ref = old[
                    (old.model == key)
                    & (old.question_source == src)
                    & (old.perturbation_intensity == x)
                ]
                if len(ref):
                    d = abs(float(ref.iloc[0].agreement_percentage) - float(y))
                    max_diff = max(max_diff, d)
                rows.append(
                    {"model": model, "source": src, "intensity": x, "agreement": y}
                )
    print("A4 dataset-level max abs diff vs plot_data.csv:", max_diff)
    pd.DataFrame(rows).to_csv(OUT / "A04_plotted_values_dataset_level.csv", index=False)

    # Composite: match create_separate_plots + create_separate_report_level_plots styling
    # Taller canvas for bottom shared legend + spacing between rows/titles/labels
    fig = plt.figure(figsize=(30, 13.5))
    gs = GridSpec(
        2,
        3,
        figure=fig,
        hspace=0.48,
        wspace=0.22,
        left=0.09,
        right=0.98,
        top=0.88,
        bottom=0.16,
    )
    row_labels = ["Dataset-level", "Report-level"]
    # Hierarchy: headings > axis titles > ticks
    heading_fs = 36
    axis_title_fs = 26
    tick_fs = 24
    legend_handles = None
    legend_labels = None
    for ci, model in enumerate(order):
        d = data_dict[model]
        for ri in range(2):
            ax = fig.add_subplot(gs[ri, ci])
            if ri == 0:
                gt_x, gt_y = d["gt_ques"]
                gen_x, gen_y = d["gen_ques"]
                (line_gt,) = ax.plot(
                    gt_x,
                    gt_y,
                    "b-o",
                    linewidth=2,
                    markersize=8,
                    label="Questions from GT Reports",
                )
                (line_gen,) = ax.plot(
                    gen_x,
                    gen_y,
                    "r-o",
                    linewidth=2,
                    markersize=8,
                    label="Questions from Generated Reports",
                )
                ax.set_ylim(0, 100)
                ylab = "Agreement (%)"
                if legend_handles is None:
                    legend_handles = [line_gt, line_gen]
                    legend_labels = [h.get_label() for h in legend_handles]
            else:
                gt_x, gt_y, gt_s = d["gt_ques_report"]
                gen_x, gen_y, gen_s = d["gen_ques_report"]
                ax.errorbar(
                    gt_x,
                    gt_y,
                    yerr=gt_s,
                    fmt="b-o",
                    linewidth=2,
                    markersize=8,
                    capsize=5,
                    capthick=2,
                    label="Questions from GT Reports",
                )
                ax.errorbar(
                    gen_x,
                    gen_y,
                    yerr=gen_s,
                    fmt="r-o",
                    linewidth=2,
                    markersize=8,
                    capsize=5,
                    capthick=2,
                    label="Questions from Generated Reports",
                )
                ax.set_ylim(0, 105)
                ylab = "Mean Agreement (%)"
            ax.set_xlim(0, 105)
            ax.grid(True, linestyle="--", alpha=0.7)
            ax.tick_params(axis="both", labelsize=tick_fs, pad=8)
            for lab in ax.get_xticklabels() + ax.get_yticklabels():
                lab.set_fontweight("bold")
            ax.set_xlabel(
                "Perturbation Intensity (%)",
                fontsize=axis_title_fs,
                fontweight="bold",
                labelpad=12,
            )
            if ci == 0:
                ax.set_ylabel(
                    ylab, fontsize=axis_title_fs, fontweight="bold", labelpad=12
                )
                ax.text(
                    -0.28,
                    0.5,
                    row_labels[ri],
                    transform=ax.transAxes,
                    fontsize=heading_fs,
                    fontweight="bold",
                    rotation=90,
                    va="center",
                    ha="center",
                )
            if ri == 0:
                ax.set_title(d["title"], fontsize=heading_fs, fontweight="bold", pad=18)
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        ncol=2,
        frameon=True,
        fontsize=22,
        prop={"weight": "bold", "size": 22},
        bbox_to_anchor=(0.5, 0.01),
    )
    save_tight(fig, "A04_perturbation")
    return {"max_diff": max_diff}


# --------------------- A5 heatmaps ---------------------
def export_a5(qa_reference: Path | None = None):
    """Re-export manuscript A5 (files historically named ExtendedData_FigA4_*) with tight pad."""
    csv_path = REPO / "outputs/IU_xray/plots/FigA4_icare_report_level_stability.csv"
    df = pd.read_csv(csv_path)
    df2 = df.rename(
        columns={
            "model": "Model",
            "reference_type": "Metric",
            "model_seed": "Model_Seed",
            "mean_icare_score": "mean",
            "std_icare_score": "std",
        }
    )
    df2["Model_Seed"] = df2["Model_Seed"].astype(str)
    # identity vs previous values export
    if qa_reference is not None and qa_reference.is_file():
        ov = pd.read_csv(qa_reference)
        # compare mean/std on overlapping cols
        merge_cols = [
            c
            for c in ["Model", "Metric", "Model_Seed", "mean", "std"]
            if c in ov.columns and c in df2.columns
        ]
        # old has figure col and maybe different names
        o2 = ov.rename(columns={c: c for c in ov.columns})
        if "mean" in o2.columns:
            a = df2.sort_values(["Model", "Metric", "Model_Seed"]).reset_index(
                drop=True
            )
            # try align
            b = o2.copy()
            if "Model" not in b.columns and "model" in b.columns:
                b = b.rename(
                    columns={
                        "model": "Model",
                        "reference_type": "Metric",
                        "model_seed": "Model_Seed",
                        "mean_icare_score": "mean",
                        "std_icare_score": "std",
                    }
                )
            b["Model_Seed"] = b["Model_Seed"].astype(str)
            b = b.sort_values(["Model", "Metric", "Model_Seed"]).reset_index(drop=True)
            dmean = float(
                np.nanmax(np.abs(a["mean"].to_numpy(float) - b["mean"].to_numpy(float)))
            )
            dstd = float(
                np.nanmax(np.abs(a["std"].to_numpy(float) - b["std"].to_numpy(float)))
            )
            print(
                f"A5 value diffs vs figures_hires values CSV: mean={dmean} std={dstd}"
            )
        else:
            print("A5: old values CSV schema unexpected; hashing source CSV only")
    print("A5 source CSV sha256", sha256(csv_path))

    model_names = [
        "mimic-cxr-findings-baseline",
        "chexpert-mimic-cxr-findings-baseline",
        "maira-2",
    ]
    model_names_for_plots = ["ChexPertPlus_MIMIC", "ChexPertPlus_Chex_MIMIC", "MAIRA2"]
    metrics = ["gen_reports_as_ref", "gt_reports_as_ref"]
    # Paper uses seed1 primarily — export seed1 both refs as the A05 pair; also keep naming clear
    # User asked for A05 as the heatmaps — typically one figure with multiple panels in paper.
    # Manuscript A5: heatmaps across seeds/models. Export seed1 gt+gen as two files OR one combined.
    # Existing paper-facing files: ExtendedData_FigA4_heatmap_*_seed1_*.pdf
    # Export seed1 both metrics with A05 prefix; also a note file listing all.
    model_seed = "1"
    exported = []
    for metric in metrics:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        im = None
        for j, model in enumerate(model_names):
            model_data = df2[
                (df2["Model"] == model)
                & (df2["Metric"] == metric)
                & (df2["Model_Seed"] == model_seed)
            ].copy()
            ax = axes[j]
            agreement_bins = [0, 20, 40, 60, 80, 100]
            std_bins = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
            hist, _, _ = np.histogram2d(
                model_data["mean"], model_data["std"], bins=[agreement_bins, std_bins]
            )
            im = ax.imshow(
                hist.T,
                origin="lower",
                aspect="auto",
                extent=[0, 100, 0, 50],
                cmap="YlGnBu",
                vmin=0,
                vmax=100,
            )
            for k in range(len(agreement_bins) - 1):
                for l in range(len(std_bins) - 1):
                    if hist[k, l] > 0:
                        ax.text(
                            (agreement_bins[k] + agreement_bins[k + 1]) / 2,
                            (std_bins[l] + std_bins[l + 1]) / 2,
                            f"{int(hist[k, l])}",
                            ha="center",
                            va="center",
                            color="black" if hist[k, l] < 50 else "white",
                            fontweight="bold",
                            fontsize=14,
                        )
            for bin_edge in agreement_bins:
                ax.axvline(bin_edge, color="gray", linestyle="--", alpha=0.5)
            for bin_edge in std_bins:
                ax.axhline(bin_edge, color="gray", linestyle="--", alpha=0.5)
            ax.set_title(
                f"{model_names_for_plots[j]}", fontsize=20, fontweight="bold", pad=15
            )
            ax.set_xlabel(
                "Mean Agreement Percentage", fontsize=20, fontweight="bold", labelpad=15
            )
            ax.tick_params(axis="both", which="major", labelsize=18)
            for tick in ax.get_xticklabels() + ax.get_yticklabels():
                tick.set_fontweight("bold")
            yticks = ax.get_yticks()
            yticklabels = [label.get_text() for label in ax.get_yticklabels()]
            new_yticks = [
                tick for tick, label in zip(yticks, yticklabels) if label != "0"
            ]
            ax.set_yticks(new_yticks)
            for tick in ax.get_yticklabels():
                tick.set_fontweight("bold")
            if j == 0:
                ax.set_ylabel(
                    "Standard Deviation", fontsize=20, fontweight="bold", labelpad=15
                )
        if im is not None:
            cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
            cbar = fig.colorbar(im, cax=cbar_ax)
            cbar.set_label("Number of Reports", fontsize=16, weight="bold", labelpad=15)
            cbar.ax.tick_params(labelsize=16)
            for tick in cbar.ax.get_yticklabels():
                tick.set_fontweight("bold")
        plt.tight_layout(rect=[0, 0, 0.9, 0.95])
        stem = f"A05_stability_heatmap_seed1_{metric}"
        save_tight(fig, stem)
        exported.append(stem)
    # Primary A05 name: use gt_reports_as_ref as canonical single deliverable pair? User asked A05.pdf/png
    # Manuscript shows multiple heatmaps — deliver both refs; also copy seed1 gt as A05_stability for convenience
    # Symlink/copy one combined? Looking at paper page — likely both refs shown across pages or one page with seeds.
    # Provide A05_*.pdf for both; also alias A05_report_stability to the pair README.
    values = df2.copy()
    values.insert(0, "figure", "ExtendedData_A5")
    values.to_csv(OUT / "A05_plotted_values.csv", index=False)
    # For Desktop naming A05.pdf — use gen_reports as first panel set matching previous hi-res default order
    shutil.copy(
        OUT / "A05_stability_heatmap_seed1_gen_reports_as_ref.pdf",
        OUT / "A05_report_stability.pdf",
    )
    shutil.copy(
        OUT / "A05_stability_heatmap_seed1_gen_reports_as_ref.png",
        OUT / "A05_report_stability.png",
    )
    shutil.copy(
        OUT / "A05_stability_heatmap_seed1_gt_reports_as_ref.pdf",
        OUT / "A05_report_stability_gt_ref.pdf",
    )
    shutil.copy(
        OUT / "A05_stability_heatmap_seed1_gt_reports_as_ref.png",
        OUT / "A05_report_stability_gt_ref.png",
    )
    return {"exported": exported}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== A2 ===")
    export_a2()
    print("=== A4 ===")
    export_a4()
    print("DONE")


if __name__ == "__main__":
    import argparse

    _ap = argparse.ArgumentParser()
    _ap.add_argument(
        "--qa-reference",
        type=Path,
        default=None,
        help="Optional legacy values CSV for QA diff (off by default)",
    )
    _qa, _ = _ap.parse_known_args()

    main()
