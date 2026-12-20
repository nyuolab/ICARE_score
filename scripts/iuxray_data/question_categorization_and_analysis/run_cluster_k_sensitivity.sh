#!/bin/bash
#SBATCH --job-name=exp4_k_sensitivity
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH -o outputs/clustering/exp4/logs/%x_%j.out
#SBATCH -e outputs/clustering/exp4/logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=${SLURM_MAIL_USER:-you@example.com}
#
# Runs both --model-seeds all and --model-seeds 1.
# Works with sbatch (from repo root) or bash inside srun. Never GPUs / login / sp-0010.

set -eo pipefail

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  ORIG_DIR="$SLURM_SUBMIT_DIR"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  ORIG_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
fi
cd "$ORIG_DIR"
mkdir -p outputs/clustering/exp4/logs

if [ -f ".env" ]; then
    echo "Loading environment variables from .env file..."
    while IFS= read -r line || [ -n "$line" ]; do
        case "$line" in
            ''|\#*) continue ;;
        esac
        if [[ "$line" == *=* ]]; then
            export "$line" 2>/dev/null || true
        fi
    done < .env
fi

PY_BIN="${PYTHON:-python3}"
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=
# KMeans determinism: cluster_k_sensitivity.py limits OpenMP/BLAS to 1 via
# threadpoolctl around cluster_questions only; these exports stay at 8 for bootstrap.

echo "Host=$(hostname) pwd=$(pwd) python=$PY_BIN submit=${SLURM_SUBMIT_DIR:-none}"
"$PY_BIN" -c "import sklearn; print('sklearn', sklearn.__version__)"

# Pass through flags like --quick / --name; always run both model-seed modes.
EXTRA=("$@")
echo "=== Exp4 model_seeds=all ==="
"$PY_BIN" src/question_categorization_and_analysis/cluster_k_sensitivity.py --model-seeds all "${EXTRA[@]}"
echo "=== Exp4 model_seeds=1 ==="
"$PY_BIN" src/question_categorization_and_analysis/cluster_k_sensitivity.py --model-seeds 1 "${EXTRA[@]}"
# Primary mode (model_seeds_all) is what the K-sensitivity figure and the Hungarian step read.
mkdir -p outputs/clustering/k_sensitivity
cp -r outputs/clustering/exp4/model_seeds_all/. outputs/clustering/k_sensitivity/
echo "=== Hungarian mapping of each K to the stored K ==="
"$PY_BIN" src/question_categorization_and_analysis/cluster_k_hungarian.py
echo "Exp4 launcher done"
