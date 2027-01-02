#!/usr/bin/env bash
#SBATCH --job-name=full-vs-base
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# How much do FastGS scores change when a reconstruction is repeated, and do the
# short base-initialized candidates (3k iterations) agree with full ones (30k)?
#
#   mkdir -p logs && sbatch full-vs-base-variability.sbatch     (from the repository root)
#
# 5 objects x 10 experiments x 3 repetitions x (1 base + 10 short + 10 full)
# = 150 bases + 1500 short + 1500 full reconstructions, all scored on 14 views.
# Repetitions 1 and 2 of all objects run first, then repetition 3.
#
# The job stops by itself shortly before the time limit. Submit it again to
# continue; finished work is kept. Each job writes the report of what exists:
#   /scratch/vc15/$USER/full-vs-base-variability/report/{report.txt,report.json,scores.csv}

# CUDA conda hooks read optional variables, so do not use set -u.
set -eo pipefail
job_end="${SLURM_JOB_END_TIME:-$(( $(date +%s) + 6 * 3600 ))}"
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"
export FASTGS_SWEEP=full-vs-base-variability
unset FASTGS_RUN_ROOT
scratch_root="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate adl4cv-learning
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$HOME/software/blender-4.5.16-linux-x64:$PATH"
export TORCH_HOME="${TORCH_HOME:-$scratch_root/.cache/torch}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TMPDIR="$scratch_root/fastgs-batch-tmp/$SLURM_JOB_ID"
export CUDA_CACHE_PATH="$scratch_root/.cache/nv/ComputeCache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
trap 'rm -rf "$TMPDIR"' EXIT

# nvidia-smi can fail on a node whose driver was just updated. Only CUDA itself matters.
node="${SLURMD_NODENAME:-$(hostname)}"
if ! python -B -c 'import torch; torch.ones(8, device="cuda").sum().item(); print("GPU:", torch.cuda.get_device_name(0))'; then
  echo "CUDA does not work on $node. Submit to another node:" >&2
  echo "  sbatch --exclude=$node full-vs-base-variability.sbatch" >&2
  exit 1
fi
echo "Node: $node"
# Downloads the five GLBs and freezes the settings; does nothing once prepared.
# Its closing hint names reconstruct.sbatch, which this run does not use.
bash prepare_reconstruction.sh | sed '/^Submit from the repository root/d'
python -B -u ObjaverseRenderer/benchmarks/full_vs_base_variability.py run \
  --repetitions 3 --threads "$SLURM_CPUS_PER_TASK" --deadline "$(( job_end - 600 ))"
