#!/usr/bin/env bash
#SBATCH --job-name=coverage
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=06:00:00
#SBATCH --output=coverage-%j.out

# Hull, depth and texture features of every action, from Reconstruction-Gain-Predictor. Resumes when resubmitted.
#   bash baselines/geometry/prepare_da3.sh /scratch/vc15/$USER/da3-runtime-1.1    login node, once
#   sbatch baselines/coverage.sbatch
# Variables: FASTGS_SCRATCH_ROOT, DA3_RUNTIME. Result: $data/coverage.pt. Copy it to data/fastgs-ijkl-full/.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from Reconstruction-Gain-Predictor}"
scratch="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
data="$scratch/fastgs-ijkl"
runtime="${DA3_RUNTIME:-$scratch/da3-runtime-1.1}"
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate "${DA3_ENV:-adl4cv-learning}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
bash baselines/geometry/check_da3.sh "$runtime"
views=()
if [[ -d "$data/views" ]]; then
  views=(--views-root "$data/views")
fi
python -u -m baselines.coverage --dataset "$data/all-psnr.jsonl" "${views[@]}" --runtime "$runtime" --output "$data/coverage.pt"
