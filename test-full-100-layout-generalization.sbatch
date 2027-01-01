#!/usr/bin/env bash
#SBATCH --job-name=test-full-100
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Fully reconstruct 30 test objects (cohort L) x 3 experiments on the 100-view
# lattice and upload them to the Hub. The base and every candidate train from
# scratch for 30k iterations (990 trainings); all 14 test views are scored.
#
# Objects, cameras and experiments are those of fastgs-new100-l-20261212, whose
# candidates train for 3k from the base. Comparing the two shows what the full
# reconstruction changes; test-300-layout-generalization, which contains the same
# 30 objects, shows what new camera layouts change.
#
#   sbatch test-full-100-layout-generalization.sbatch        (from the repository root)
#
# 1. This GPU job first queues the sync job, which starts when this job ends for
#    any reason, including the time limit.
# 2. It downloads the objects (first run only), then reconstructs and scores them
#    one at a time.
# 3. The sync job (this same file, without a GPU) uploads views and scores.
#
# This may need more than one job. Submit it again after both jobs have ended to
# resume; finished trainings are reused.
# Upload only: sbatch --gres=none --cpus-per-task=1 --mem=4G test-full-100-layout-generalization.sbatch sync
# FASTGS_SYNC_PYTHON can name the Python that has huggingface_hub.

# CUDA conda hooks read optional variables, so do not use set -u.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"

script=test-full-100-layout-generalization.sbatch
export FASTGS_SWEEP=test-full-100-layout-generalization
unset FASTGS_RUN_ROOT FASTGS_PIPELINED  # The pipelined mode only supports --use-candidate-base.
hub_repo=NiklasKoch/reconstruction_gains
scratch_root="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
run_root="/scratch/vc15/$USER/$FASTGS_SWEEP"  # As in ObjaverseRenderer/sweeps/$FASTGS_SWEEP.json.
env_python="$HOME/miniforge3/envs/adl4cv-learning/bin/python"

find_sync_python() {
  local candidate
  for candidate in ${FASTGS_SYNC_PYTHON:+"$FASTGS_SYNC_PYTHON"} python python3 \
      "$HOME/miniforge3/bin/python" "$env_python"; do
    if PYTHONPATH=ObjaverseRenderer "$candidate" -B -c \
        'import sync_reconstruction_hub, evaluate_metrics, face_views' 2>/dev/null; then
      command -v "$candidate"
      return
    fi
  done
  echo "No Python with huggingface_hub found. Set FASTGS_SYNC_PYTHON and submit again." >&2
  return 1
}

sync_run() {
  "$FASTGS_SYNC_PYTHON" -B -u ObjaverseRenderer/sync_reconstruction.py sync \
    --run-root "$run_root" --views-root "$run_root/views" --results-root "$run_root/results" \
    --staging-dir "$run_root/.fastgs-sync/$FASTGS_SWEEP" --dataset-id "$FASTGS_SWEEP" \
    --job-id "$1" --repo "$hub_repo"
}

FASTGS_SYNC_PYTHON=$(find_sync_python)
export FASTGS_SYNC_PYTHON
if ! command -v zstd >/dev/null; then
  export PATH="$PATH:$HOME/miniforge3/bin:${env_python%/*}"
  command -v zstd >/dev/null || { echo "zstd not found; the sync needs it." >&2; exit 1; }
fi

if [[ "${1:-}" == sync ]]; then
  sync_run "${2:-unknown}"
  exit
elif (( $# )); then
  echo "Usage: sbatch $script [sync]" >&2
  exit 2
fi

# Check the Hub login now instead of hours later in the sync job.
"$FASTGS_SYNC_PYTHON" -B -c '
import sys
from huggingface_hub import HfApi
api = HfApi()
print("Hub user:", api.whoami()["name"])
if not api.repo_info(sys.argv[1], repo_type="dataset").private:
    raise SystemExit(f"{sys.argv[1]} is not private; the sync would refuse to upload.")' "$hub_repo"

# Queue the sync before the work, so that it also runs after a timeout.
sync_here=0
if sync_job=$(sbatch --parsable --export=ALL --dependency="afterany:${SLURM_JOB_ID:?}" \
    --job-name=test-full-100-sync --gres=none --cpus-per-task=1 --mem=4G --time=02:00:00 \
    "$script" sync "$SLURM_JOB_ID"); then
  echo "Sync job ${sync_job%%;*} starts when this job ends: logs/test-full-100-sync_${sync_job%%;*}.out"
else
  sync_here=1
  echo "This node cannot submit jobs, so the sync runs at the end of this job instead." >&2
fi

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

# Downloads the GLBs and freezes the settings; does nothing once prepared.
# Its closing hint names reconstruct.sbatch, which this run does not use.
bash prepare_reconstruction.sh | sed '/^Submit from the repository root/d'

# One object per line. Fails if the settings changed.
listing=$("$env_python" -B -c '
import sys
sys.path.insert(0, "ObjaverseRenderer")
import orchestrator
print(*orchestrator.check_prepared_run()["objects"], sep="\n")')
mapfile -t objects <<< "$listing"
exec 9> "$run_root/.test-full-100-layout.lock"
flock -n 9 || { echo "Another job is already working on $run_root." >&2; exit 1; }
echo "Full reconstruction, 100-view lattice: ${#objects[@]} objects in $run_root on ${SLURMD_NODENAME:-unknown}"

status=0
for object_id in "${objects[@]}"; do
  echo "=== $object_id ($(date '+%F %T'))"
  # Without --use-candidate-base, every candidate trains from scratch.
  # A failed reconstruction does not stop the others; a resubmission retries it.
  python -B -u ObjaverseRenderer/orchestrator.py --object-id "$object_id" \
    --continue-on-error || status=1
  # The six cube-face views complete the 14 test views (8 corners + 6 faces).
  python -B -u ObjaverseRenderer/render_face_views.py --run-root "$run_root" \
    --threads "$SLURM_CPUS_PER_TASK" --object-id "$object_id" || status=1
  python -B -u ObjaverseRenderer/score_face_views.py --run-root "$run_root" --object-id "$object_id" || status=1
done

"$env_python" -B - "$run_root" <<'PY' || status=1
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
done = failed = 0
for path in sorted((root / 'results').glob('*/*/results.json')):
    result = json.loads(path.read_text())
    for name, record in result['reconstructions'].items():
        if record['status'] in ('complete', 'redundant') and name in result.get('metrics_14view', {}):
            done += 1
        else:
            failed += 1
            print(f"Incomplete: {result['object_id']} / {result['experiment_id']} / {name}: {record['status']}")
print(f'{done} entries with 14-view scores (1170 expected: 990 trained, 180 redundant), {failed} incomplete.')
raise SystemExit(bool(failed))
PY

if (( sync_here )); then
  sync_run "$SLURM_JOB_ID" || status=1
fi
exit "$status"
