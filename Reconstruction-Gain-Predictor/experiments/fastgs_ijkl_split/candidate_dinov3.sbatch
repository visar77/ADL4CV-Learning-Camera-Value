#!/usr/bin/env bash
#SBATCH --job-name=candidate-dinov3
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=06:00:00
#SBATCH --output=candidate-dinov3-%j.out

# DINOv3 encodings of every candidate image, for the model that sees the candidate (balanced_tiers.py --experiment candview).
# Submit from Reconstruction-Gain-Predictor; resubmit to resume:
#   sbatch experiments/fastgs_ijkl_split/candidate_dinov3.sbatch
# Needs the sweep run folders on scratch and the runtime of da3_geometry/prepare.sh RUNTIME dinov3.
# Variables: FASTGS_SCRATCH_ROOT, DA3_RUNTIME. Copy the result to data/fastgs-ijkl-full/ on the workstation.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from Reconstruction-Gain-Predictor}"
scratch="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
runtime="${DA3_RUNTIME:-$scratch/da3-runtime-1.1}"
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate "${DA3_ENV:-adl4cv-learning}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
bash da3_geometry/check_runtime.sh "$runtime" dinov3
python -u experiments/fastgs_ijkl_split/candidate_dinov3.py --scratch "$scratch" --runtime "$runtime" \
  --output "$scratch/fastgs-ijkl/candidate-dinov3"
