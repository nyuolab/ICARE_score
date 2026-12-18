#!/usr/bin/env python3
"""Build Fig3b and FigA5 (report stability) CSVs from frozen mcqa_eval under data/processed/results/iuxray/."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
IUXRAY_ROOT = REPO / "data/processed/results/iuxray"
PLOTS = REPO / "outputs/IU_xray/plots"

MODELS_FIG3B = [
    "chexpert-mimic-cxr-findings-baseline",
    "mimic-cxr-findings-baseline",
    "maira-2",
]
MODELS_FIGA4 = [
    "mimic-cxr-findings-baseline",
    "chexpert-mimic-cxr-findings-baseline",
    "maira-2",
]


def build_fig3b() -> Path:
    rows = []
    eval_seeds = ["123"]
    model_seeds = ["1"]
    ref_types = ["gt_reports_as_ref", "gen_reports_as_ref"]
    for model_seed in model_seeds:
        for eval_seed in eval_seeds:
            for model in MODELS_FIG3B:
                for ref_type in ref_types:
                    path = (
                        IUXRAY_ROOT
                        / model
                        / f"model_seed_{model_seed}"
                        / f"eval_seed_{eval_seed}"
                        / "shuffled_ans_choices_data"
                        / ref_type
                        / "mcqa_eval"
                        / "mcq_eval_report_level_stats.csv"
                    )
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    df = pd.read_csv(path)
                    df["model"] = model
                    df["reference_type"] = ref_type
                    df["model_seed"] = int(model_seed)
                    df["eval_seed"] = int(eval_seed)
                    df = df.rename(
                        columns={
                            "Report_ID": "report_id",
                            "Agreement_Percentage": "icare_score",
                        }
                    )
                    rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out = out[
        [
            "model",
            "reference_type",
            "model_seed",
            "eval_seed",
            "report_id",
            "icare_score",
        ]
    ]
    PLOTS.mkdir(parents=True, exist_ok=True)
    dest = PLOTS / "Fig3b_icare_score_distributions.csv"
    out.to_csv(dest, index=False)
    return dest


def build_figa4_stability() -> Path:
    eval_seeds = ["123", "456", "789", "101", "202"]
    model_seeds = ["1", "2", "3", "4", "5"]
    ref_types = ["gen_reports_as_ref", "gt_reports_as_ref"]
    chunks = []
    for eval_seed in eval_seeds:
        for model in MODELS_FIGA4:
            for model_seed in model_seeds:
                for ref_type in ref_types:
                    path = (
                        IUXRAY_ROOT
                        / model
                        / f"model_seed_{model_seed}"
                        / f"eval_seed_{eval_seed}"
                        / "shuffled_ans_choices_data"
                        / ref_type
                        / "mcqa_eval"
                        / "mcq_eval_report_level_stats.csv"
                    )
                    if not path.is_file():
                        continue
                    df = pd.read_csv(path)
                    df["model"] = model
                    df["reference_type"] = ref_type
                    df["model_seed"] = model_seed
                    df["eval_seed"] = eval_seed
                    chunks.append(df)
    if not chunks:
        raise RuntimeError(f"No mcqa_eval inputs under {IUXRAY_ROOT}")
    df_all = pd.concat(chunks, ignore_index=True).rename(
        columns={"Report_ID": "report_id", "Agreement_Percentage": "icare_score"}
    )
    stats = (
        df_all.groupby(["model", "reference_type", "model_seed", "report_id"])[
            "icare_score"
        ]
        .agg(mean_icare_score="mean", std_icare_score="std", num_eval_seeds="count")
        .reset_index()
    )
    PLOTS.mkdir(parents=True, exist_ok=True)
    dest = PLOTS / "FigA4_icare_report_level_stability.csv"
    stats.to_csv(dest, index=False)
    return dest


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--iuxray-root", type=Path, default=IUXRAY_ROOT)
    parser.add_argument("--plots-dir", type=Path, default=PLOTS)
    args = parser.parse_args()
    args.plots_dir.mkdir(parents=True, exist_ok=True)
    mod = sys.modules[__name__]
    saved_iuxray, saved_plots = mod.IUXRAY_ROOT, mod.PLOTS
    mod.IUXRAY_ROOT, mod.PLOTS = args.iuxray_root, args.plots_dir
    f3 = build_fig3b()
    f4 = build_figa4_stability()
    mod.IUXRAY_ROOT, mod.PLOTS = saved_iuxray, saved_plots
    print(f"Wrote {f3}")
    print(f"Wrote {f4}")


if __name__ == "__main__":
    main()
