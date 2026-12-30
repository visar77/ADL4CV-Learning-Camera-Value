#!/usr/bin/env bash
#SBATCH --job-name=features-all
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=06:00:00
#SBATCH --output=features-all-%j.out

# Submit from Reconstruction-Gain-Predictor:  sbatch da3_geometry/features_all.sbatch
# All 14 sweeps (cohort split I/J validation, K/L test). Three resumable steps:
#   1. manifest over the scratch run folders -> $out/all-psnr.jsonl (kept; REBUILD_MANIFEST=1 redoes it)
#   2. LVSM candidate features (lvsm_features.py, 512 px, bf16) -> $out/lvsm512-bf16/features.pt
#      (encoded contexts are not cached: they would need 20-40 GB)
#   3. DA3 tokens + hull/texture + extras (tokens.sbatch) -> $out/da3-tokens/tokens.pt
# Same variables as tokens.sbatch (DA3_EXTRAS, LVSM_CHECKPOINT). Resubmit to resume.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from Reconstruction-Gain-Predictor}"
scratch="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
out="${1:-$scratch/fastgs-ijkl}"
runtime="${2:-$scratch/da3-runtime-1.1}"
lvsm="${LVSM_CHECKPOINT:-$PWD/lvsm_scene_encoder_decoder_res512.pt}"
if [[ ! -s "$lvsm" ]]; then
  lvsm="$PWD/data/weights/lvsm_scene_encoder_decoder_res512.pt"
fi
if [[ ! -s "$lvsm" ]]; then
  echo "Missing LVSM weights. Set LVSM_CHECKPOINT to lvsm_scene_encoder_decoder_res512.pt." >&2
  exit 1
fi
export LVSM_CHECKPOINT="$lvsm"

source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate "${DA3_ENV:-adl4cv-learning}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
# Checked first, so a damaged runtime does not surface after an hour of LVSM features.
if [[ ",${DA3_EXTRAS-dinov3,lvsm}," == *,dinov3,* ]]; then
  bash da3_geometry/check_runtime.sh "$runtime" dinov3
else
  bash da3_geometry/check_runtime.sh "$runtime"
fi

mkdir -p "$out"
exec 9>"$out/.features.lock"
if ! flock -n 9; then
  echo "Another job already uses $out." >&2
  exit 1
fi
# A full run writes about 14 GB: tokens.pt is 7 GB and its shards take about as much again.
# To resume a run that has written part of it, lower MIN_FREE_GB.
free_gb=$(df --output=avail -BG "$out" | tail -1 | tr -dc 0-9)
echo "Free space at $out: ${free_gb} GB"
if (( free_gb < ${MIN_FREE_GB:-16} )); then
  echo "Less than ${MIN_FREE_GB:-16} GB free at $out. Set MIN_FREE_GB to resume a partly finished run." >&2
  exit 1
fi
if [[ ! -s "$out/all-psnr.jsonl" || "${REBUILD_MANIFEST:-0}" == 1 ]]; then
  python -u -m da3_geometry.all_sweeps_manifest --scratch "$scratch" --output "$out"
fi
python -u lvsm_features.py --dataset "$out/all-psnr.jsonl" --views-root "$out/views" \
  --output "$out/lvsm512-bf16" --lvsm-checkpoint "$lvsm" --image-size 512 --lvsm-latent-tokens 3072 \
  --device cuda --precision bf16 --candidate-batch-size 1 --no-context-cache
bash da3_geometry/tokens.sbatch "$out" "$runtime" "$out/da3-tokens"
