#!/usr/bin/env python3
"""A5 original-look PDF only: identical plotting to results_compilation.ipynb cell 13.
Writes ONLY PDFs for seed1 (dpi=600, pdf.fonttype=42). Does not overwrite original PNGs
or touch other figures/data.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# pdf.fonttype only — not a plotting change
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "a5_original_pdf_only"
OUT.mkdir(parents=True, exist_ok=True)

# ---- exact notebook config / plotting (seed1 only for paper A5 deliverables) ----
DATASET = "IU_xray"
def _resolve_outputs_root(input_dir: str | None) -> str:
    if input_dir:
        base = Path(input_dir).expanduser().resolve()
        if not base.is_dir():
            raise SystemExit(f"--input-dir does not exist: {base}")
        return str(base)
    rrg = os.environ.get("RRGEVAL_BASE_DATA_PATH", "").strip()
    if not rrg:
        raise SystemExit(
            "Missing RRG evaluation outputs. Set RRGEVAL_BASE_DATA_PATH to the RRG eval "
            "repository root, or pass --input-dir pointing at its outputs/ directory."
        )
    root = Path(rrg).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"RRGEVAL_BASE_DATA_PATH is not a directory: {root}")
    out = root / "outputs"
    if not out.is_dir():
        raise SystemExit(f"Expected outputs/ under RRGEVAL_BASE_DATA_PATH: {out}")
    return str(out)


def _parse_args():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Path to RRG eval outputs/ (default: $RRGEVAL_BASE_DATA_PATH/outputs)",
    )
    return ap.parse_args()


_cli = _parse_args()
BASE_DIR = _resolve_outputs_root(_cli.input_dir)
model_names = ["mimic-cxr-findings-baseline", "chexpert-mimic-cxr-findings-baseline", "maira-2"]
model_names_for_plots = ["ChexPertPlus_MIMIC", "ChexPertPlus_Chex_MIMIC", "MAIRA2"]

model_seeds = ["1"]
eval_seeds = ["123", "456", "789", "101", "202"]
metrics = ["gen_reports_as_ref", "gt_reports_as_ref"]
output_dir = str(OUT)
ORIG_PNG_DIR = Path(BASE_DIR) / DATASET / "_summary" / "variation_analysis"


def get_file_path(eval_seed, model, model_seed, metric):
    return os.path.join(
        BASE_DIR,
        DATASET,
        model,
        f"model_seed_{model_seed}",
        f"eval_seed_{eval_seed}",
        "shuffled_ans_choices_data",
        metric,
        "mcqa_eval",
        "mcq_eval_report_level_stats.csv",
    )


data_list = []
for eval_seed in eval_seeds:
    for model in model_names:
        for model_seed in model_seeds:
            for metric in metrics:
                file_path = get_file_path(eval_seed, model, model_seed, metric)
                if os.path.exists(file_path):
                    df = pd.read_csv(file_path)
                    df["Model"] = model
                    df["Metric"] = metric
                    df["Model_Seed"] = model_seed
                    df["Eval_Seed"] = eval_seed
                    data_list.append(df)
                else:
                    print(f"Warning: File not found: {file_path}")

if not data_list:
    raise ValueError("No data files were found. Please check the paths and parameters.")

df_all = pd.concat(data_list, ignore_index=True)
print(f"Loaded {len(data_list)} files with a total of {len(df_all)} records")

std_results = []
for model in model_names:
    for model_seed in model_seeds:
        for metric in metrics:
            mask = (
                (df_all["Model"] == model)
                & (df_all["Model_Seed"] == model_seed)
                & (df_all["Metric"] == metric)
            )
            subset = df_all[mask]
            if subset["Eval_Seed"].nunique() > 1:
                report_stats = (
                    subset.groupby("Report_ID")["Agreement_Percentage"]
                    .agg(["std", "mean"])
                    .reset_index()
                )
                report_stats["Model"] = model
                report_stats["Model_Seed"] = model_seed
                report_stats["Metric"] = metric
                report_stats["Num_Eval_Seeds"] = subset["Eval_Seed"].nunique()
                std_results.append(report_stats)
            else:
                print(f"Skipping {model}, seed {model_seed}, {metric} - insufficient eval seeds")

if not std_results:
    raise ValueError("No standard deviation results could be calculated.")

df_std = pd.concat(std_results, ignore_index=True)
print(f"Calculated standard deviations for {len(df_std)} report-model-seed-metric combinations")

hist_dump = {}

for metric in metrics:
    for i, model_seed in enumerate(model_seeds):
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        for j, model in enumerate(model_names):
            model_data = df_std[
                (df_std["Model"] == model)
                & (df_std["Metric"] == metric)
                & (df_std["Model_Seed"] == model_seed)
            ].copy()

            ax = axes[j]

            if len(model_data) > 0:
                agreement_bins = [0, 20, 40, 60, 80, 100]
                std_bins = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]

                hist, xedges, yedges = np.histogram2d(
                    model_data["mean"],
                    model_data["std"],
                    bins=[agreement_bins, std_bins],
                )

                hist_dump[f"seed{model_seed}_{metric}_{model}"] = hist.astype(int).tolist()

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
                        x_center = (agreement_bins[k] + agreement_bins[k + 1]) / 2
                        y_center = (std_bins[l] + std_bins[l + 1]) / 2
                        if hist[k, l] > 0:
                            ax.text(
                                x_center,
                                y_center,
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

                ax.set_title(f"{model_names_for_plots[j]}", fontsize=20, fontweight="bold", pad=15)
                ax.set_xlabel("Mean Agreement Percentage", fontsize=20, fontweight="bold", labelpad=15)

                ax.tick_params(axis="both", which="major", labelsize=18)

                for tick in ax.get_xticklabels():
                    tick.set_fontweight("bold")

                yticks = ax.get_yticks()
                yticklabels = [label.get_text() for label in ax.get_yticklabels()]
                new_yticks = [tick for tick, label in zip(yticks, yticklabels) if label != "0"]
                ax.set_yticks(new_yticks)

                for tick in ax.get_yticklabels():
                    tick.set_fontweight("bold")

                if j == 0:
                    ax.set_ylabel("Standard Deviation", fontsize=20, fontweight="bold", labelpad=15)
            else:
                ax.text(0.5, 0.5, "No data available", ha="center", va="center", transform=ax.transAxes)

        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label("Number of Reports", fontsize=16, weight="bold", labelpad=15)

        cbar.ax.tick_params(labelsize=16)
        for tick in cbar.ax.get_yticklabels():
            tick.set_fontweight("bold")

        plt.tight_layout(rect=[0, 0, 0.9, 0.95])
        # ONLY change vs notebook: also save PDF at dpi=600 (keep default bbox; do not overwrite PNG)
        stem = f"heatmap_agreement_vs_std_seed{model_seed}_{metric}"
        pdf_path = os.path.join(output_dir, f"{stem}.pdf")
        plt.savefig(pdf_path, dpi=600)
        print(f"saved {pdf_path} size={os.path.getsize(pdf_path)}")
        plt.close(fig)

# Persist hist counts for verification
(OUT / "seed1_hist_counts.json").write_text(json.dumps(hist_dump, indent=2))
print("wrote", OUT / "seed1_hist_counts.json")

# Cross-check against stored FigA4 CSV if present (same aggregation used historically)
figa4 = Path(BASE_DIR) / DATASET / "plots" / "FigA4_icare_report_level_stability.csv"
if figa4.is_file():
    print("FigA4 CSV present at", figa4, "(not used for plotting; notebook paths used)")

print("ORIG PNGs (untouched):")
for metric in metrics:
    p = ORIG_PNG_DIR / f"heatmap_agreement_vs_std_seed1_{metric}.png"
    print(" ", p, "exists" if p.is_file() else "MISSING", p.stat().st_size if p.is_file() else "")
print("DONE")
