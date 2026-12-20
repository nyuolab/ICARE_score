#!/usr/bin/env bash
# Run paper analyses in pipeline order. Each stage reads prior outputs/ under the repo
# (or ICARE_DATA_ROOT when set). Stages skip with a clear message when inputs are missing.
#
# Usage:
#   bash scripts/reproduce.sh              # analyses + figures (+ export unless SKIP_EXPORT=1)
#   ICARE_DATA_ROOT=/path/to/assets bash scripts/reproduce.sh
#   RUN_ICARE=1 bash scripts/reproduce.sh  # also run dataset Slurm/bash ICARE launchers (long)
#   SKIP_EXPORT=1 bash scripts/reproduce.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '1,20p' "$0"
  exit 0
fi
PYTHON="${PYTHON:-python3}"
export MPLBACKEND=Agg
DATA_ROOT="${ICARE_DATA_ROOT:-$ROOT}"
CLUSTERING="${ROOT}/outputs/clustering"
QCAT="${ROOT}/outputs/IU_xray/_summary/question_categorization_and_analysis"
IU_SAMPLE_STATS="${ROOT}/outputs/IU_xray/maira-2/model_seed_1/eval_seed_123/shuffled_ans_choices_data/gt_reports_as_ref/mcqa_eval/mcq_eval_report_level_stats.csv"
RADPREF_MCQA_GT="${DATA_ROOT}/outputs/radpref/eval_seed_123/shuffled_ans_choices_data/gt_reports_as_ref/mcqa_eval/mcq_eval_report_level_stats.csv"
REXVAL_MCQA_GT="${DATA_ROOT}/outputs/rexval/rexval_test_200/eval_seed_123/shuffled_ans_choices_data/gt_reports_as_ref/mcqa_eval/mcq_eval_report_level_stats.csv"
IUXRAY_BT_BASE="${DATA_ROOT}/outputs/IU_xray/baselines"
CTRL_PERT="${ROOT}/outputs/IU_xray/maira-2/model_seed_1/eval_seed_123"

skip_if_missing() {
  local path="$1"
  local reason="$2"
  shift 2
  if [[ ! -e "$path" ]]; then
    echo "skipped: needs ${path} — ${reason}"
    return 0
  fi
  "$@"
}

echo "=== Stage 1: ICARE per dataset (generation → filter → eval) ==="
if [[ "${RUN_ICARE:-0}" == "1" ]]; then
  echo "RUN_ICARE=1: run scripts/iuxray_data/*.sh, scripts/radpref_data/icare_radpref.sh, scripts/rexval_data/icare_rexval.sh manually or via sbatch."
else
  echo "skipped: set RUN_ICARE=1 to launch dataset ICARE jobs (requires LLM + report CSVs)."
fi

echo "=== Stage 2: IU question clustering (combine → embed/cluster → analysis) ==="
if [[ -f "${QCAT}/clustered_questions.csv" ]] && [[ -f "${QCAT}/cluster_names.json" ]]; then
  echo "using existing IU clustering in folder: $(cd "${QCAT}" && pwd -P)"
  echo "  (cluster_names.json modified $(date -r "${QCAT}/cluster_names.json" '+%Y-%m-%d'); set RUN_IU_CLUSTERING=1 to re-run)"
elif [[ "${RUN_IU_CLUSTERING:-0}" == "1" ]]; then
  skip_if_missing "${QCAT}/combined_mcqa_data.csv" "IU clustering combine step" \
    bash scripts/iuxray_data/question_categorization_and_analysis/create_combined_questions.sh
  skip_if_missing "${QCAT}/question_embeddings.pkl" "IU embedding/clustering (LLM naming)" \
    bash scripts/iuxray_data/question_categorization_and_analysis/question_embedding_and_clustering.sh
  skip_if_missing "${QCAT}/clustered_questions.csv" "IU cluster_analysis" \
    bash scripts/iuxray_data/question_categorization_and_analysis/cluster_analysis.sh
else
  echo "skipped: no clustering at ${QCAT}; set RUN_IU_CLUSTERING=1 after IU mcqa_eval trees exist."
fi

echo "=== Stage 3: Clinical alignment stats (RadPref / ReXVal) ==="
skip_if_missing "$RADPREF_MCQA_GT" "RadPref paired stats" \
  "$PYTHON" scripts/radpref_data/run_radpref_paired_stats.py
skip_if_missing "$RADPREF_MCQA_GT" "RadPref correlation panels" \
  "$PYTHON" scripts/radpref_data/plot_radpref_correlation.py
skip_if_missing "$REXVAL_MCQA_GT" "ReXVal pairwise alignment" \
  "$PYTHON" scripts/rexval_data/run_rexval_pairwise_alignment.py
skip_if_missing "$REXVAL_MCQA_GT" "ReXVal alignment stats" \
  "$PYTHON" scripts/rexval_data/run_rexval_alignment_stats.py
skip_if_missing "$REXVAL_MCQA_GT" "ReXVal correlation panels" \
  "$PYTHON" scripts/rexval_data/plot_rexval_correlation.py

echo "=== Stage 4: Score-gap panels ==="
skip_if_missing "$RADPREF_MCQA_GT" "score-gap triptych inputs" \
  "$PYTHON" scripts/run_score_gap.py

echo "=== Stage 5: K-sensitivity (+ Hungarian mapping) / seed-consistency (no LLM; reads Stage 2 output) ==="
if [[ "${RUN_CLUSTERING_SUPP:-0}" == "1" ]]; then
  skip_if_missing "${QCAT}/question_embeddings.pkl" "K-sensitivity + Hungarian mapping" \
    bash scripts/iuxray_data/question_categorization_and_analysis/run_cluster_k_sensitivity.sh
  skip_if_missing "${QCAT}/clustered_questions_with_names.csv" "seed consistency" \
    bash scripts/iuxray_data/question_categorization_and_analysis/run_seed_consistency.sh
else
  echo "skipped: set RUN_CLUSTERING_SUPP=1 to recompute K-sensitivity / seed consistency (several CPU hours)."
fi

echo "=== Stage 6: IU paper CSVs + quantitative plots ==="
skip_if_missing "$IU_SAMPLE_STATS" "IU Fig3b / stability CSV build" \
  "$PYTHON" scripts/iuxray_data/build_iuxray_paper_csvs.py
skip_if_missing "$IUXRAY_BT_BASE" "IU-Xray quantitative bar chart inputs" \
  "$PYTHON" plot_iuxray_quantitative.py
skip_if_missing "${ROOT}/outputs/IU_xray/plots/iuxray_bt_results.csv" "Bradley–Terry Fig3a CSV (needs iuxray_bt_results.csv)" \
  "$PYTHON" plot_bt_quantitative_results.py
skip_if_missing "${ROOT}/outputs/IU_xray/maira-2/model_seed_1/eval_seed_123" "IU perturbation agreement plots" \
  "$PYTHON" src/plot_agreement_with_perturbation_stats.py --dataset iuxray --base_dir "$ROOT/outputs/IU_xray"
skip_if_missing "$CTRL_PERT" "controlled perturbation figure" \
  "$PYTHON" src/plot_controlled_perturbation.py

echo "=== Stage 7: Supplementary paper figures ==="
skip_if_missing "${CLUSTERING}/k_sensitivity/scores_K20.csv" "Ext Fig A10 plots" \
  "$PYTHON" scripts/paper_figures/plot_k_sensitivity.py --clustering-root "$CLUSTERING"
skip_if_missing "${CLUSTERING}/seed_consistency/across_seed_summary.csv" "Ext Fig A11 plots" \
  "$PYTHON" scripts/paper_figures/plot_seed_consistency.py --clustering-root "$CLUSTERING"
skip_if_missing "${ROOT}/outputs/radpref/radpref_panel_triptych.csv" "Ext Fig A9 triptych plots" \
  "$PYTHON" scripts/paper_figures/plot_score_gap_triptychs.py
"$PYTHON" scripts/paper_figures/plot_extended_a2_a4.py || echo "skipped: plot_extended_a2_a4.py failed (check RadPref/ReXVal outputs)"
if [[ -n "${RRGEVAL_BASE_DATA_PATH:-}" ]] && [[ -d "${RRGEVAL_BASE_DATA_PATH}/outputs" ]]; then
  "$PYTHON" scripts/paper_figures/export_extended_a5_pdf.py
else
  echo "skipped: needs RRGEVAL_BASE_DATA_PATH/outputs — Extended Data A5 PDF (optional)"
fi

if [[ "${SKIP_EXPORT:-0}" == "1" ]]; then
  echo "skipped: SKIP_EXPORT=1 — not running export_source_data.py"
else
  echo "=== Stage 8 (optional): Source Data export for journal bundle ==="
  "$PYTHON" scripts/export_source_data.py
fi