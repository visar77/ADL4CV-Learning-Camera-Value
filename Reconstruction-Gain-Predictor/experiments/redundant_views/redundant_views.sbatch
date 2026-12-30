#!/usr/bin/env bash
#SBATCH --job-name=redundant-views
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=03:00:00
#SBATCH --output=redundant-views-%j.out

# DA3 features of the redundant candidates. Submit from Reconstruction-Gain-Predictor; resubmit to resume:
#   sbatch experiments/redundant_views/redundant_views.sbatch
# Variables: FASTGS_SCRATCH_ROOT, DA3_RUNTIME. Result: $data/redundant-views/redundant-tokens.pt (about 60 MB)
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from Reconstruction-Gain-Predictor}"
scratch="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
data="$scratch/fastgs-ijkl"
runtime="${DA3_RUNTIME:-$scratch/da3-runtime-1.1}"
if [[ ! -s "$data/all-psnr.jsonl" ]]; then
  echo "Missing $data/all-psnr.jsonl" >&2
  exit 1
fi
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate "${DA3_ENV:-adl4cv-learning}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
bash da3_geometry/check_runtime.sh "$runtime"
views=()
if [[ -d "$data/views" ]]; then
  views=(--views-root "$data/views")
fi
python -u experiments/redundant_views/extract.py --dataset "$data/all-psnr.jsonl" "${views[@]}" \
  --runtime "$runtime" --output "$data/redundant-views"
