#!/usr/bin/env bash
#SBATCH --job-name=da3-tokens
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=06:00:00
#SBATCH --output=da3-tokens-%j.out

# Third step of features_all.sbatch, which also builds the manifest. To run it alone, submit from
# Reconstruction-Gain-Predictor:  sbatch da3_geometry/tokens.sbatch
# Optional arguments: [data dir with all-psnr.jsonl] [runtime from prepare.sh] [output dir].
# Every object is extracted (no labels are read). Finished contexts are saved as shards,
# so resubmitting the same command resumes.
# Extra backbones: DA3_EXTRAS (default dinov3,lvsm; empty for DA3 only). DINOv3 needs
# prepare.sh RUNTIME dinov3. The LVSM weights are lvsm_scene_encoder_decoder_res512.pt here or in
# data/weights/, or set LVSM_CHECKPOINT.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from Reconstruction-Gain-Predictor}"
scratch="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
data="${1:-$scratch/fastgs-ijkl}"
runtime="${2:-$scratch/da3-runtime-1.1}"
out="${3:-$data/da3-tokens}"
manifest="$data/all-psnr.jsonl"
if [[ ! -s "$manifest" ]]; then
  echo "Missing or empty input manifest: $manifest. Run da3_geometry/features_all.sbatch or pass the directory that holds it." >&2
  exit 1
fi
if [[ ! -s "$runtime/model/model.safetensors" ]]; then
  echo "Missing DA3 runtime at $runtime. Run on the login node: bash da3_geometry/prepare.sh $runtime" >&2
  exit 1
fi

extras="${DA3_EXTRAS-dinov3,lvsm}"
extra_args=(--extra "$extras")
if [[ ",$extras," == *,dinov3,* && ! -s "$runtime/dinov3/model.safetensors.sha256" ]]; then
  echo "Missing DINOv3 at $runtime/dinov3. Run on the login node: bash da3_geometry/prepare.sh $runtime dinov3" >&2
  exit 1
fi
if [[ ",$extras," == *,lvsm,* ]]; then
  lvsm="${LVSM_CHECKPOINT:-$PWD/lvsm_scene_encoder_decoder_res512.pt}"
  if [[ ! -s "$lvsm" ]]; then
    lvsm="$PWD/data/weights/lvsm_scene_encoder_decoder_res512.pt"
  fi
  if [[ ! -s "$lvsm" ]]; then
    echo "Missing LVSM weights. Set LVSM_CHECKPOINT to lvsm_scene_encoder_decoder_res512.pt." >&2
    exit 1
  fi
  extra_args+=(--lvsm-checkpoint "$lvsm")
fi
echo "Extra backbones: ${extras:-none}"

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
if [[ ",${DA3_EXTRAS-dinov3,lvsm}," == *,dinov3,* ]]; then
  bash da3_geometry/check_runtime.sh "$runtime" dinov3
else
  bash da3_geometry/check_runtime.sh "$runtime"
fi
exec python -u -m da3_geometry.tokens --dataset "$manifest" "${view_args[@]}" \
  --runtime "$runtime" --output "$out" --device cuda --resolution 504 "${extra_args[@]}"
