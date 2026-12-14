#!/usr/bin/env bash
#SBATCH --job-name=da3-tokens
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=da3-tokens-%j.out

# Submit from Reconstruction-Gain-Predictor:  sbatch da3_geometry/tokens.sbatch
# Optional arguments: [data dir with all-psnr.jsonl] [runtime from prepare.sh] [output dir].
# G/H test objects are skipped inside the script. Finished contexts are saved as shards,
# so resubmitting the same command resumes.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from Reconstruction-Gain-Predictor}"
scratch="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
data="${1:-$scratch/fastgs-lvsm-all}"
runtime="${2:-$scratch/da3-runtime-1.1}"
out="${3:-$scratch/fastgs-da3-tokens}"
manifest="$data/all-psnr.jsonl"
if [[ ! -s "$manifest" ]]; then
  echo "Missing or empty input manifest: $manifest. Pass the LVSM output directory as the first argument." >&2
  exit 1
fi
if [[ ! -s "$runtime/model/model.safetensors" ]]; then
  echo "Missing DA3 runtime at $runtime. Run on the login node: bash da3_geometry/prepare.sh $runtime" >&2
  exit 1
fi

view_args=()
if [[ -d "$data/views" ]]; then
  view_args=(--views-root "$data/views")
fi
echo "Input manifest: $(readlink -f -- "$manifest")"

source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate "${DA3_ENV:-adl4cv-learning}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec python -u -m da3_geometry.tokens --dataset "$manifest" "${view_args[@]}" \
  --runtime "$runtime" --output "$out" --device cuda --resolution 504
