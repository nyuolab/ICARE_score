#!/usr/bin/env bash
# Reproduce in-scope paper analyses and figures. Requires RRGEVAL_BASE_DATA_PATH and prior pipeline outputs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
CLUSTERING="${ROOT}/data/processed/clustering"
export MPLBACKEND=Agg

echo "=== Clinical alignment ==="
"$PYTHON" scripts/radpref_data/run_radpref_paired_stats.py
"$PYTHON" scripts/radpref_data/plot_radpref_correlation.py || true
"$PYTHON" scripts/rexval_data/run_rexval_pairwise_alignment.py
"$PYTHON" scripts/rexval_data/run_rexval_alignment_stats.py
"$PYTHON" scripts/rexval_data/plot_rexval_correlation.py || true
"$PYTHON" scripts/run_score_gap.py || true

echo "=== IU X-ray / Fig. 3 / perturbation (uses RRGEVAL_BASE_DATA_PATH outputs) ==="
"$PYTHON" plot_iuxray_quantitative.py || true
"$PYTHON" plot_bt_quantitative_results.py || true
"$PYTHON" src/plot_controlled_perturbation.py || true

echo "=== Paper figures (from data/processed/clustering/) ==="
"$PYTHON" scripts/paper_figures/plot_k_sensitivity.py --clustering-root "$CLUSTERING"
"$PYTHON" scripts/paper_figures/plot_seed_consistency.py --clustering-root "$CLUSTERING"
"$PYTHON" scripts/paper_figures/plot_score_gap_triptychs.py
"$PYTHON" scripts/paper_figures/plot_extended_a2_a4.py
"$PYTHON" scripts/paper_figures/export_extended_a5_pdf.py

echo "=== Source Data export ==="
"$PYTHON" scripts/export_source_data.py
