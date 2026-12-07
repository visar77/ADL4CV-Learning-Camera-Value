#!/usr/bin/env bash
#SBATCH --job-name=da3-geometry
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=da3-extract-%j.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from Reconstruction-Gain-Predictor}"
scratch="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
data="${1:-$scratch/fastgs-lvsm-all}"
runtime="${2:-$scratch/da3-runtime}"
out="${3:-$scratch/fastgs-da3-cache}"
manifest="$data/all-psnr.jsonl"
if [[ ! -s "$manifest" ]]; then
  echo "Missing or empty DA3 input manifest: $manifest. Pass the LVSM output directory as the first argument." >&2
  exit 1
fi

view_args=()
if [[ -d "$data/views" ]]; then
  view_args=(--views-root "$data/views")
fi
echo "DA3 input manifest: $(readlink -f -- "$manifest")"

source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate "${DA3_ENV:-adl4cv-learning}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
exec python -u -m da3_geometry.extract --dataset "$manifest" "${view_args[@]}" \
  --runtime "$runtime" --output "$out" --device cuda --resolution 504 --grid 64 --stride 4
