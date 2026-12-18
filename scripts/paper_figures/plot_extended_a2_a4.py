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

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/figures/extended_a2_a4"
PAD = 0.02
DPI = 600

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
def export_a2():
    """Run original correlation figure code with OUT redirected and tighter pad."""
    src = REPO / "scripts/radpref_data/plot_radpref_correlation.py"
    # Load as module then monkeypatch by exec with modified OUT — cleaner: exec file
    # with patched globals after reading and rewriting save paths in a temp copy.
    text = src.read_text()
    # Redirect OUT_DIR and tighten pad; keep figsize/fonts; set fonttype; only save fig1
    text2 = text.replace(
        'OUT_DIR              = BASE / "ICARE_score/outputs/radpref"',
        f'OUT_DIR              = Path("{OUT}")',
    )
    text2 = text2.replace("pad_inches=0.3", f"pad_inches={PAD}")
    # Ensure pdf.fonttype before first save
    if "pdf.fonttype" not in text2:
        text2 = text2.replace(
            "import matplotlib.pyplot as plt",
            "import matplotlib.pyplot as plt\nplt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})",
        )
    # Stop after figure 1 (correlation) — skip forest plots for this export
    marker = "# ===========================================================================\n# Figure 2 & 3 — Forest plots"
    if marker in text2:
        text2 = text2.split(marker)[0] + "\nprint('A2 correlation export done')\n"
    # Still write correlation CSV for identity check
    # Keep the CSV write that comes after forests? It's after marker — add CSV write from panel
    # Actually CSV write is after forests. Recompute CSV by keeping through panel write only if before forests.
    # Looking at script: CSV is at end after forests. For identity we compare to existing panel CSV.
    tmp = OUT / "_tmp_a2_export.py"
    tmp.write_text(text2)
    # hash input panel before
    old_csv = REPO / "data/processed/results/radpref/panel_radpref_correlation.csv"
    old_hash = sha256(old_csv) if old_csv.is_file() else None
    old_pdf = OUT / "A02_radpref_corr.pdf"
    print("A2 old panel CSV hash", old_hash)
    ns = {"__name__": "__main__", "__file__": str(tmp)}
    code = compile(text2, str(tmp), "exec")
    exec(code, ns)
    # rename outputs to A02_*
    src_pdf = OUT / "radpref_correlation_with_icare.pdf"
    src_png = OUT / "radpref_correlation_with_icare.png"
    if src_pdf.is_file():
        src_pdf.replace(OUT / "A02_radpref_corr.pdf")
        src_png.replace(OUT / "A02_radpref_corr.png")
    # Compare: recompute averaged values from same CSV (script didn't rewrite deployment CSV)
    df = pd.read_csv(old_csv)
    df.to_csv(OUT / "A02_panel_radpref_correlation.csv", index=False)
    print(
        "A2 used stored panel CSV (unchanged deployment); figure regenerated with same code path"
    )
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
