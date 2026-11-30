#!/usr/bin/env python3
"""Re-export Extended Data Fig. A4 heatmaps from stored FigA4 CSV only.

Source notebook: results_compilation.ipynb (Extended Data Fig. A4).
Data: ICARE_score/outputs/IU_xray/plots/FigA4_icare_report_level_stability.csv
Changed: output path, dpi=600, PDF+pdf.fonttype=42 (was PNG dpi=300).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "results" / "revision_r2" / "figures_hires"
FIGA4_CSV = Path(
    "/gpfs/data/oermannlab/users/rd3571/ICARE_score/outputs/IU_xray/plots/"
    "FigA4_icare_report_level_stability.csv"
)

model_names = [
    "mimic-cxr-findings-baseline",
    "chexpert-mimic-cxr-findings-baseline",
    "maira-2",
]
model_names_for_plots = ["ChexPertPlus_MIMIC", "ChexPertPlus_Chex_MIMIC", "MAIRA2"]
# Published artefacts only retained seed1 PNGs; re-export all seeds present in CSV
# but match original naming. Prefer seeds that appear in CSV.
metrics = ["gen_reports_as_ref", "gt_reports_as_ref"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    df = pd.read_csv(FIGA4_CSV)
    # Align column names with notebook plot fields
    df = df.rename(
        columns={
            "model": "Model",
            "reference_type": "Metric",
            "model_seed": "Model_Seed",
            "mean_icare_score": "mean",
            "std_icare_score": "std",
        }
    )
    df["Model_Seed"] = df["Model_Seed"].astype(str)
    # Save plotted values (full CSV used)
    values = df.copy()
    values.insert(0, "figure", "ExtendedData_FigA4")
    values.to_csv(OUT_DIR / "ExtendedData_FigA4_values.csv", index=False)

    model_seeds = sorted(df["Model_Seed"].unique(), key=lambda x: int(x))
    for metric in metrics:
        for model_seed in model_seeds:
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            im = None
            for j, model in enumerate(model_names):
                model_data = df[
                    (df["Model"] == model)
                    & (df["Metric"] == metric)
                    & (df["Model_Seed"] == model_seed)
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
            if im is not None:
                cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
                cbar = fig.colorbar(im, cax=cbar_ax)
                cbar.set_label("Number of Reports", fontsize=16, weight="bold", labelpad=15)
                cbar.ax.tick_params(labelsize=16)
                for tick in cbar.ax.get_yticklabels():
                    tick.set_fontweight("bold")
            plt.tight_layout(rect=[0, 0, 0.9, 0.95])
            stem = f"ExtendedData_FigA4_heatmap_agreement_vs_std_seed{model_seed}_{metric}"
            fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", dpi=600, format="pdf")
            fig.savefig(OUT_DIR / f"{stem}.png", bbox_inches="tight", dpi=600, format="png")
            plt.close(fig)
            print("saved", stem)
    print("Wrote ExtendedData_FigA4_values.csv from", FIGA4_CSV)


if __name__ == "__main__":
    main()
