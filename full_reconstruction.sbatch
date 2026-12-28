#!/usr/bin/env bash
#SBATCH --job-name=full-recon
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Train the base and every candidate from scratch (no --use-candidate-base) and
# score all 14 test views, one object at a time. Submitted by full_reconstruction.sh,
# which also runs this file directly for the local test. Rerun to resume.
# Arguments, if any, limit the run: <object-id> <experiment-id> <candidate-id>...

# CUDA conda hooks read optional variables, so do not use set -u.
set -eo pipefail
export FASTGS_SWEEP=full-reconstruction-inference-set
unset FASTGS_PIPELINED  # The pipelined mode only supports --use-candidate-base.

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
  scratch_root="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
  export PATH="$HOME/software/blender-4.5.16-linux-x64:$PATH"
  export TORCH_HOME="${TORCH_HOME:-$scratch_root/.cache/torch}"
  export CUDA_CACHE_PATH="$scratch_root/.cache/nv/ComputeCache"
  export TMPDIR="$scratch_root/fastgs-batch-tmp/$SLURM_JOB_ID"
  mkdir -p "$CUDA_CACHE_PATH"
else
  cd "$(dirname "${BASH_SOURCE[0]}")"
  # Blender from snap cannot read /tmp, so keep temporary files in the run folder.
  export TMPDIR="${FASTGS_RUN_ROOT:?Use full_reconstruction.sh --local-test}/tmp"
fi
threads="${SLURM_CPUS_PER_TASK:-$(nproc)}"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate adl4cv-learning
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="$threads"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

# First line: run root. Then one object per line. Fails if the settings changed.
listing=$(python -B - <<'PY'
import sys
sys.path.insert(0, 'ObjaverseRenderer')
import orchestrator
print(orchestrator.CONFIG['run_root'], *orchestrator.check_prepared_run()['objects'], sep='\n')
PY
)
mapfile -t objects <<< "$listing"
run_root="${objects[0]}"
objects=("${objects[@]:1}")
experiment=
candidates=()
if (( $# )); then
  objects=("$1")
  experiment="${2:?Usage: <object-id> <experiment-id> <candidate-id>...}"
  candidates=("${@:3}")
fi
exec 9> "$run_root/.full-recon.lock"
flock -n 9 || { echo "Another job is already working on $run_root." >&2; exit 1; }
echo "Full reconstruction: ${#objects[@]} objects in $run_root on ${SLURMD_NODENAME:-$(hostname)}"

status=0
for object_id in "${objects[@]}"; do
  echo "=== $object_id ($(date '+%F %T'))"
  if (( ${#candidates[@]} )); then
    for candidate in "${candidates[@]}"; do
      python -B -u ObjaverseRenderer/orchestrator.py --object-id "$object_id" \
        --experiment-id "$experiment" --candidate-id "$candidate" || status=1
    done
  else
    # A failed reconstruction does not stop the others; a resubmission retries it.
    python -B -u ObjaverseRenderer/orchestrator.py --object-id "$object_id" --continue-on-error || status=1
  fi
  # Redundancy candidates repeat the base, so they get the base's scores.
  python -B ObjaverseRenderer/remaining_objects.py fill-redundancy \
    --run-root "$run_root" --results-root "$run_root/results" || status=1
  # The six cube-face views complete the 14 test views (8 corners + 6 faces).
  python -B -u ObjaverseRenderer/render_face_views.py --run-root "$run_root" \
    --threads "$threads" --object-id "$object_id" || status=1
  python -B -u ObjaverseRenderer/score_face_views.py --run-root "$run_root" --object-id "$object_id" || status=1
done

python -B - "$run_root" "${#candidates[@]}" <<'PY' || status=1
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
expected = 'limited run' if int(sys.argv[2]) else '390 expected: 330 trained, 60 redundant'
print(f'{done} entries with 14-view scores ({expected}), {failed} incomplete.')
raise SystemExit(bool(failed))
PY
exit "$status"
