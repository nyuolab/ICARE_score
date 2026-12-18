#!/usr/bin/env bash
# Reproduce in-scope paper analyses. Frozen tables: data/processed/results/ and data/processed/clustering/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-/gpfs/data/oermannlab/users/rd3571/.conda/envs/rrg-eval-clean/bin/python}"
CLUSTERING="${ROOT}/data/processed/clustering"
export MPLBACKEND=Agg

ICARE_SCORE="${ICARE_SCORE:-/gpfs/data/oermannlab/users/rd3571/ICARE_score}"
RADPREF_MCQA_GT="${ICARE_SCORE}/outputs/radpref/eval_seed_123/shuffled_ans_choices_data/gt_reports_as_ref/mcqa_eval/mcq_eval_report_level_stats.csv"
REXVAL_MCQA_GT="${ICARE_SCORE}/outputs/rexval/rexval_test_200/eval_seed_123/shuffled_ans_choices_data/gt_reports_as_ref/mcqa_eval/mcq_eval_report_level_stats.csv"
IUXRAY_BT_BASE="${ICARE_SCORE}/outputs/IU_xray/baselines"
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

echo "=== IU-Xray Fig3b / FigA4 stability from frozen mcqa ==="
"$PYTHON" scripts/iuxray_data/build_iuxray_paper_csvs.py

echo "=== Clinical alignment (external mcqa_eval) ==="
skip_if_missing "$RADPREF_MCQA_GT" "RadPref paired stats / correlation" \
  "$PYTHON" scripts/radpref_data/run_radpref_paired_stats.py
skip_if_missing "$RADPREF_MCQA_GT" "RadPref correlation plot" \
  "$PYTHON" scripts/radpref_data/plot_radpref_correlation.py
skip_if_missing "$REXVAL_MCQA_GT" "ReXVal pairwise alignment" \
  "$PYTHON" scripts/rexval_data/run_rexval_pairwise_alignment.py
skip_if_missing "$REXVAL_MCQA_GT" "ReXVal alignment stats" \
  "$PYTHON" scripts/rexval_data/run_rexval_alignment_stats.py
skip_if_missing "$REXVAL_MCQA_GT" "ReXVal correlation plot" \
  "$PYTHON" scripts/rexval_data/plot_rexval_correlation.py
skip_if_missing "$RADPREF_MCQA_GT" "Score-gap triptych recompute" \
  "$PYTHON" scripts/run_score_gap.py

echo "=== IU X-ray optional plots (external baselines / perturbation trees) ==="
skip_if_missing "$IUXRAY_BT_BASE" "IU-Xray quantitative + BT inputs" \
  "$PYTHON" plot_iuxray_quantitative.py
"$PYTHON" plot_bt_quantitative_results.py
skip_if_missing "${ROOT}/data/processed/results/iuxray/maira-2/model_seed_1/eval_seed_123" \
  "IU-Xray perturbation agreement plots" \
  "$PYTHON" src/plot_agreement_with_perturbation_stats.py --dataset iuxray --base_dir "$ROOT/data/processed/results/iuxray"
skip_if_missing "$CTRL_PERT" "Controlled perturbation figure (local eval tree)" \
  "$PYTHON" src/plot_controlled_perturbation.py

echo "=== Paper figures (data/processed/clustering/) ==="
"$PYTHON" scripts/paper_figures/plot_k_sensitivity.py --clustering-root "$CLUSTERING"
"$PYTHON" scripts/paper_figures/plot_seed_consistency.py --clustering-root "$CLUSTERING"
"$PYTHON" scripts/paper_figures/plot_score_gap_triptychs.py
"$PYTHON" scripts/paper_figures/plot_extended_a2_a4.py
if [[ -n "${RRGEVAL_BASE_DATA_PATH:-}" ]] && [[ -d "${RRGEVAL_BASE_DATA_PATH}/outputs" ]]; then
  "$PYTHON" scripts/paper_figures/export_extended_a5_pdf.py
else
  echo "skipped: needs RRGEVAL_BASE_DATA_PATH/outputs — Extended Data A5 PDF (not in Source Data export)"
fi

echo "=== Source Data export ==="
"$PYTHON" scripts/export_source_data.py
