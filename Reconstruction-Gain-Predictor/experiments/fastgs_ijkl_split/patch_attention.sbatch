#!/usr/bin/env bash
#SBATCH --job-name=patch-attention
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=06:00:00
#SBATCH --output=patch-attention-%j.out

# Submit from Reconstruction-Gain-Predictor:  sbatch experiments/fastgs_ijkl_split/patch_attention.sbatch
# Needs patch-inputs.pt in the data directory (patch_attention.py inputs, on the workstation) and the
# manifest, views and da3-tokens/tokens.pt of da3_geometry/features_all.sbatch. To chain both jobs:
#   job=$(sbatch --parsable da3_geometry/features_all.sbatch)
#   sbatch --dependency=afterok:$job experiments/fastgs_ijkl_split/patch_attention.sbatch
# Two resumable steps:
#   1. DA3 patch tokens per context -> $data/da3-patches-full
#   2. all arms, schemes and seeds  -> $data/patch-attention-full
# Optional arguments: [data dir] [DA3 runtime]. Resubmit to resume.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from Reconstruction-Gain-Predictor}"
scratch="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
data="${1:-$scratch/fastgs-ijkl}"
runtime="${2:-$scratch/da3-runtime-1.1}"
for file in "$data/all-psnr.jsonl" "$data/patch-inputs.pt" "$data/da3-tokens/tokens.pt" \
    "$runtime/model/model.safetensors"; do
  if [[ ! -s "$file" ]]; then
    echo "Missing $file" >&2
    exit 1
  fi
done
free_gb=$(df --output=avail -BG "$data" | tail -1 | tr -dc 0-9)
echo "Free space at $data: ${free_gb} GB"
if [[ ! -f "$data/da3-patches-full/basis.pt" ]] && (( free_gb < ${MIN_FREE_GB:-20} )); then
  echo "Less than ${MIN_FREE_GB:-20} GB free at $data." >&2
  exit 1
fi

source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate "${DA3_ENV:-adl4cv-learning}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
bash da3_geometry/check_runtime.sh "$runtime"

view_args=()
if [[ -d "$data/views" ]]; then
  view_args=(--views-root "$data/views")
fi
python -u -m da3_geometry.patch_tokens --dataset "$data/all-psnr.jsonl" "${view_args[@]}" \
  --inputs "$data/patch-inputs.pt" --runtime "$runtime" --output "$data/da3-patches-full"
python -u experiments/fastgs_ijkl_split/patch_attention.py fit --inputs "$data/patch-inputs.pt" \
  --patches "$data/da3-patches-full" --tokens "$data/da3-tokens/tokens.pt" --output "$data/patch-attention-full"
