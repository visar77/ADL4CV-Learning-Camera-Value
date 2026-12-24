#!/usr/bin/env bash
#SBATCH --job-name=rri-oracle
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=06:00:00
#SBATCH --output=rri-oracle-%j.out

# True RRI of the K/L actions, from Reconstruction-Gain-Predictor. Needs rri-inputs.json (inputs.py) in $data.
#   bash experiments/rri_oracle/rri_oracle.sbatch --test   login node: unit tests, Blender, every input file; no GPU
#   sbatch experiments/rri_oracle/rri_oracle.sbatch        resubmit to resume
# Variables: RRI_LIMIT (first N objects), BLENDER, FASTGS_SCRATCH_ROOT. Result: $data/rri/rri-labels.pt
set -eo pipefail
if [[ "${1:-}" != --test ]]; then
  cd "${SLURM_SUBMIT_DIR:?Submit from Reconstruction-Gain-Predictor}"
fi
scratch="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
data="$scratch/fastgs-ijkl"
blender="${BLENDER:-$HOME/software/blender-4.5.16-linux-x64/blender}"
if [[ ! -s "$data/rri-inputs.json" ]]; then
  echo "Missing $data/rri-inputs.json" >&2
  exit 1
fi
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate "${DA3_ENV:-adl4cv-learning}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4
args=(--inputs "$data/rri-inputs.json" --scratch "$scratch" --output "$data/rri" --blender "$blender")
if [[ -n "${RRI_LIMIT:-}" ]]; then
  args+=(--limit "$RRI_LIMIT")
fi
if [[ "${1:-}" == --test ]]; then
  "$blender" --background --version | head -1
  python experiments/rri_oracle/test_rri.py
  exec python -u experiments/rri_oracle/labels.py "${args[@]}" --check
fi
python -u experiments/rri_oracle/labels.py "${args[@]}"
