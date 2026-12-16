#!/usr/bin/env bash
#SBATCH --job-name=fastgs-face-views
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Render the six cube-face test views and score every existing checkpoint on them.
# Usage (repository root): sbatch face_views.sbatch <run-root> [<run-root> ...]
# Each run root holds views/, results/ and reconstructions/. Rerun to resume.
# Set FACE_VIEWS_STAGE=render or score to run one stage only.
# As an array job, task i handles only the i-th run root, so run roots run in
# parallel on separate nodes: sbatch --array=0-<n-1>%4 face_views.sbatch <run-root>...

# CUDA conda hooks read optional variables, so do not use set -u.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"
if (( $# == 0 )); then
  echo "Usage: sbatch face_views.sbatch <run-root> [<run-root> ...]" >&2
  exit 2
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if (( SLURM_ARRAY_TASK_ID >= $# )); then
    echo "Array task $SLURM_ARRAY_TASK_ID has no run root (only $# given)." >&2
    exit 2
  fi
  set -- "${@:SLURM_ARRAY_TASK_ID+1:1}"
fi
stage="${FACE_VIEWS_STAGE:-all}"
if [[ "$stage" != all && "$stage" != render && "$stage" != score ]]; then
  echo "FACE_VIEWS_STAGE must be all, render or score." >&2
  exit 2
fi
scratch_root="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate adl4cv-learning
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$HOME/software/blender-4.5.16-linux-x64:$PATH"
export OMP_NUM_THREADS=4
export TMPDIR="$scratch_root/fastgs-batch-tmp/${SLURM_JOB_ID:?}"
export CUDA_CACHE_PATH="$scratch_root/.cache/nv/ComputeCache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
trap 'rm -rf "$TMPDIR"' EXIT
echo "Face views: job $SLURM_JOB_ID on ${SLURMD_NODENAME:-unknown}, stage $stage"

status=0
for run_root in "$@"; do
  if [[ ! -d "$run_root/views" || ! -d "$run_root/results" ]]; then
    echo "Skipping $run_root: no views/ and results/ there." >&2
    status=1
    continue
  fi
  echo "=== $run_root"
  if [[ "$stage" != score ]]; then
    python -B -u ObjaverseRenderer/render_face_views.py --run-root "$run_root" \
      --threads "$SLURM_CPUS_PER_TASK" || status=1
  fi
  if [[ "$stage" != render ]]; then
    python -B -u ObjaverseRenderer/score_face_views.py --run-root "$run_root" || status=1
  fi
done
exit "$status"
