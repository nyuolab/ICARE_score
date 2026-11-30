#!/usr/bin/env python3
"""Re-export Extended Data Fig. A3 from stored dataset-level agreement CSVs.

Source: results_compilation.ipynb cell (Extended Data Fig. A3).
Only output path / dpi / PDF+fonttype changed vs notebook; layout/colours/labels kept.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "results" / "revision_r2" / "figures_hires"

MODEL_SEEDS = [1, 2, 3, 4, 5]
EVAL_SEEDS = [123, 456, 789, 202, 101]
DATASET = "IU_xray"
MODELS = ["chexpert-mimic-cxr-findings-baseline", "mimic-cxr-findings-baseline", "maira-2"]
DATA_TYPES = ["orig_data", "shuffled_data"]

# Seaborn Set2 first two colours (notebook palette)
COLOR_MAPPING = {
    "Questions from Ground Truth Reports": "#66c2a5",
    "Questions from Generated Reports": "#fc8d62",
}


def load_data() -> pd.DataFrame:
    results = []
    for model in MODELS:
        for seed in MODEL_SEEDS:
            for eval_seed in EVAL_SEEDS:
                for data_type in DATA_TYPES:
                    prefix = (
                        f"/gpfs/data/oermannlab/users/rd3571/ICARE_score/outputs/"
                        f"{DATASET}/{model}/model_seed_{seed}/eval_seed_{eval_seed}"
                    )
                    if data_type == "orig_data":
                        gen_path = f"{prefix}/orig_data/gen_reports_as_ref/mcqa_eval/mcq_eval_dataset_level_agreement_stats.csv"
                        gt_path = f"{prefix}/orig_data/gt_reports_as_ref/mcqa_eval/mcq_eval_dataset_level_agreement_stats.csv"
                    else:
                        gen_path = f"{prefix}/shuffled_ans_choices_data/gen_reports_as_ref/mcqa_eval/mcq_eval_dataset_level_agreement_stats.csv"
                        gt_path = f"{prefix}/shuffled_ans_choices_data/gt_reports_as_ref/mcqa_eval/mcq_eval_dataset_level_agreement_stats.csv"
                    if not (os.path.exists(gen_path) and os.path.exists(gt_path)):
                        continue
                    gen_df = pd.read_csv(gen_path)
                    gt_df = pd.read_csv(gt_path)
                    results.append(
                        {
                            "Model": model,
                            "Model Seed": seed,
                            "Eval Seed": eval_seed,
                            "Data Type": "Original" if data_type == "orig_data" else "Shuffled",
                            "Type": "Questions from Ground Truth Reports",
                            "Agreement Score (%)": gt_df["agreement_percentage"].iloc[0],
                        }
                    )
                    results.append(
                        {
                            "Model": model,
                            "Model Seed": seed,
                            "Eval Seed": eval_seed,
                            "Data Type": "Original" if data_type == "orig_data" else "Shuffled",
                            "Type": "Questions from Generated Reports",
                            "Agreement Score (%)": gen_df["agreement_percentage"].iloc[0],
                        }
                    )
    return pd.DataFrame(results)


def plot_std_histogram_by_model(df: pd.DataFrame, data_type: str, output_dir: Path) -> pd.DataFrame:
    plt.rcParams.update(
        {
            "font.size": 14,
            "font.weight": "bold",
            "axes.labelsize": 16,
            "axes.titlesize": 18,
            "axes.labelweight": "bold",
            "legend.fontsize": 14,
            "legend.title_fontsize": 16,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    # Keep notebook title mapping verbatim
    title_mapping = {
        MODELS[0]: "CheXpertPlus_MIMIC",
        MODELS[1]: "CheXpertPlus_Chex_MIMIC",
        MODELS[2]: "MAIRA2",
    }
    values_rows = []
    for report_type, color in COLOR_MAPPING.items():
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
        for i, model in enumerate(MODELS):
            std_data = []
            for seed in MODEL_SEEDS:
                values = df[
                    (df["Model"] == model)
                    & (df["Data Type"] == data_type)
                    & (df["Type"] == report_type)
                    & (df["Model Seed"] == seed)
                ]["Agreement Score (%)"]
                if len(values) > 1:
                    std_val = float(np.std(values))
                    std_data.append({"Model Seed": seed, "Standard Deviation": std_val})
                    values_rows.append(
                        {
                            "figure": "ExtendedData_FigA3",
                            "data_type": data_type,
                            "report_type": report_type,
                            "model": model,
                            "model_display": title_mapping.get(model, model),
                            "model_seed": seed,
                            "std_agreement_pct": std_val,
                            "n_eval_seeds": int(len(values)),
                        }
                    )
            std_df = pd.DataFrame(std_data)
            ax = axes[i]
            if len(std_df) > 0:
                max_std = std_df["Standard Deviation"].max()
                bin_edges = np.linspace(0, max(5, np.ceil(max_std)), 9)
                ax.hist(
                    std_df["Standard Deviation"].values,
                    bins=bin_edges,
                    color=color,
                    edgecolor="white",
                    linewidth=0.5,
                )
                custom_title = title_mapping.get(model, model.replace("-", " ").title())
                ax.set_title(f"{custom_title}", fontweight="bold")
                if i == 0:
                    ax.set_ylabel("Count of Model Seeds", fontweight="bold")
                ax.set_xlabel("Standard Deviation of Agreement Scores (%)", fontweight="bold")
                ax.grid(True, linestyle="--", alpha=0.7)
                ax.set_xlim(left=0)
                ax.set_ylim(bottom=0, top=6)
                max_count = int(np.ceil(ax.get_ylim()[1]))
                ax.set_yticks(range(0, max_count + 1))
                for label in ax.get_xticklabels() + ax.get_yticklabels():
                    label.set_fontweight("bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        stem = f"ExtendedData_FigA3_std_distribution_histogram_{report_type.replace(' ', '_')}_{data_type}"
        fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", dpi=600, format="pdf")
        fig.savefig(output_dir / f"{stem}.png", bbox_inches="tight", dpi=600, format="png")
        plt.close(fig)
        print("saved", stem)
    return pd.DataFrame(values_rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    if df.empty:
        raise SystemExit("No stored agreement CSVs found for A3")
    values = plot_std_histogram_by_model(df, "Shuffled", OUT_DIR)
    values.to_csv(OUT_DIR / "ExtendedData_FigA3_values.csv", index=False)
    print("Wrote ExtendedData_FigA3_values.csv rows=", len(values))


if __name__ == "__main__":
    main()
