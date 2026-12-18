#!/usr/bin/env python3
"""Collect the data behind each in-scope paper figure and table into one folder.

Writes one CSV per item to ``outputs/source_data/`` (gitignored), named as in the
paper's Source Data files. Only reads saved outputs, so run the analysis
scripts first (see README). Most files are byte copies of an analysis output;
the rest are column selections described next to each entry below.

Not produced here (Colab notebooks, later release): Fig. 2a-c, Extended Data
Figs. A1 and A3, and the RRG-Pref rows of Extended Data Table A5.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

RADPREF = Path("outputs/radpref")
REXVAL_STATS = Path("outputs/rexval/rexval_test_200/clinical_alignment_stats")
IUXRAY_PLOTS = Path("outputs/IU_xray/plots")
SCORE_GAP = Path("results/revision_r2/exp3")
K_SENSITIVITY = Path("results/revision_r2/exp4/model_seeds_all")
# Paper A10 grid values were frozen under results/revision_r2/final/ (K=30 clustering
# is sensitive to BLAS thread count / node; see exp4/logs/kmeans_refit_*.log).
FIG_A10 = Path("results/revision_r2/final/SourceData_R2_csv")
HUNGARIAN_A6 = Path(
    "results/revision_r2/source_data/c9_hungarian_tables/TableA6_pct_same_side_hungarian.csv"
)
HUNGARIAN_A7 = Path(
    "results/revision_r2/source_data/c9_hungarian_tables/TableA7_concept_side_by_K_hungarian.csv"
)
FIG_A11_SD = Path("outputs/hires_figA_fullpage/SourceData_R2_csv")

# Source Data file -> analysis output copied unchanged.
COPIES = {
    "Fig2d_radpref_alignment.csv": RADPREF / "panel_radpref_forest_per_rater.csv",
    "Fig2e_rexval_alignment.csv": REXVAL_STATS
    / "pairwise_tiemismatch/panel_rexval_forest_per_rater_pairwise_tiemismatch.csv",
    "Fig3a_bradley_terry_rankings.csv": IUXRAY_PLOTS / "Fig3a_bradley_terry_rankings.csv",
    "Fig3b_icare_score_distributions.csv": IUXRAY_PLOTS / "Fig3b_icare_score_distributions.csv",
    "Fig3c_matched_perturbation.csv": IUXRAY_PLOTS / "controlled_perturbation_data.csv",
    "ExtFigA2_radpref_correlations.csv": RADPREF / "panel_radpref_correlation.csv",
    "FigA4_perturbation.csv": IUXRAY_PLOTS
    / "perturbation_word_level/model_seed_1/eval_seed_123/plot_data.csv",
    "FigA5_icare_report_level_stability.csv": IUXRAY_PLOTS
    / "FigA4_icare_report_level_stability.csv",
    "ExtFigA8_rexval_top1.csv": REXVAL_STATS / "clinician_set/panel_rexval_forest_per_rater.csv",
    "ExtFigA9_radpref_score_gap.csv": SCORE_GAP / "radpref_panel_triptych.csv",
    "ExtFigA9_rexval_score_gap.csv": SCORE_GAP / "rexval_panel_triptych.csv",
    "ExtFigA10_k_sensitivity.csv": FIG_A10 / "FigB_grid.csv",
    "ExtFigA11_seed_consistency.csv": FIG_A11_SD / "FigA_panels_abc.csv",
    "ExtFigA11_cluster_names.csv": FIG_A11_SD / "FigA_key.csv",
    "ExtFigA11_cluster_table.csv": FIG_A11_SD / "TableA_clusters.csv",
    "ExtFigA11_summary.csv": FIG_A11_SD / "TableA_summary.csv",
    "ExtTabA1_rexval_correlations.csv": Path(
        "outputs/rexval/rexval_test_200/rexval_correlation_table.csv"
    ),
}

# Extended Data Table A5 shows differences and 95% CIs only.
PAIRED_DIFFERENCES = {
    "ExtTabA5_radpref.csv": RADPREF / "clinical_alignment_stats/radpref_paired_comparisons.csv",
    "ExtTabA5_rexval.csv": REXVAL_STATS / "pairwise_tiemismatch/paired_differences.csv",
}
P_VALUE_COLUMNS = (
    "p-value",
    "Holm-adjusted p (within dataset)",
    "Significant (within dataset)",
)

MODEL_NAMES = {
    "mimic-cxr-findings-baseline": "CheXpertPlus_MIMIC",
    "chexpert-mimic-cxr-findings-baseline": "CheXpertPlus_Chex_MIMIC",
    "maira-2": "MAIRA2",
}
SIDE_OF_DIAGONAL = {"omission-dominated": "below", "hallucination-dominated": "above"}
COLAB_ONLY = (
    "Fig2a_score_gap_quintiles.csv",
    "Fig2b_rrgpref_alignment.csv",
    "Fig2c_question_endorsement.csv",
    "ExtFigA1_question_relevance_by_cluster.csv",
    "ExtFigA3_rrgpref_pearson.csv",
    "ExtTabA5_rrgpref.csv",
)


def drop_columns(src: Path, dst: Path, columns: tuple[str, ...]) -> None:
    with src.open(newline="") as f:
        rows = list(csv.reader(f))
    keep = [i for i, name in enumerate(rows[0]) if name not in columns]
    with dst.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerows([row[i] for i in keep] for row in rows)


def fig4_cluster_scores(root: Path, dst: Path) -> None:
    """Fig. 4 (and Extended Data Table A3 counts): K = 20 cluster scores and names."""
    scores = pd.read_csv(root / K_SENSITIVITY / "scores_K20.csv")
    names = json.loads((root / K_SENSITIVITY / "cluster_names_K20.json").read_text())
    scores = scores.assign(_order=scores["Model"].map(list(MODEL_NAMES).index))
    scores = scores.sort_values(["_order", "Cluster"])
    out = pd.DataFrame(
        {
            "model": scores["Model"].map(MODEL_NAMES),
            "cluster_id": scores["Cluster"],
            "cluster_name": scores["Cluster"].astype(str).map(names),
            "ICARE_GT": scores["GT"],
            "ICARE_GEN": scores["GEN"],
            "n_questions": scores["n_gt"],
            "n_gt": scores["n_gt"],
            "n_gen": scores["n_gen"],
            "side_of_diagonal": scores["label"].map(SIDE_OF_DIAGONAL),
        }
    )
    out.to_csv(dst, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root (default: %(default)s)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output folder (default: <root>/outputs/source_data)",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.out_dir or root / "outputs" / "source_data"
    out.mkdir(parents=True, exist_ok=True)

    extra_paths = [HUNGARIAN_A6, HUNGARIAN_A7]
    missing = [
        str(p)
        for p in [*COPIES.values(), *PAIRED_DIFFERENCES.values(), *extra_paths]
        if not (root / p).is_file()
    ]
    missing += [
        str(K_SENSITIVITY / f)
        for f in ("scores_K20.csv", "cluster_names_K20.json")
        if not (root / K_SENSITIVITY / f).is_file()
    ]
    if missing:
        raise SystemExit("Missing analysis outputs (run the analyses first):\n  " + "\n  ".join(missing))

    for name, src in COPIES.items():
        shutil.copyfile(root / src, out / name)
    for name, src in PAIRED_DIFFERENCES.items():
        drop_columns(root / src, out / name, P_VALUE_COLUMNS)
    fig4_cluster_scores(root, out / "Fig4_cluster_scores.csv")
    shutil.copyfile(root / HUNGARIAN_A6, out / "ExtTabA6_k_sensitivity_summary.csv")
    shutil.copyfile(root / HUNGARIAN_A7, out / "ExtTabA7_k_sensitivity_by_concept.csv")

    written = sorted(p.name for p in out.glob("*.csv"))
    print(f"Wrote {len(written)} files to {out}")
    print("Not produced here (Colab):", ", ".join(COLAB_ONLY))


if __name__ == "__main__":
    main()
