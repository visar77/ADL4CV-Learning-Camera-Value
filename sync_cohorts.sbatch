#!/usr/bin/env bash
#SBATCH --job-name=fastgs-sync-cohorts
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=none
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Stage and upload several finished sweeps, one after the other (see run_cohorts.sh).
# Usage: sbatch sync_cohorts.sbatch <hub-repo> <run-root> [<run-root> ...]
# Each run root's folder name is its Hub dataset ID. Unchanged archives are skipped on a rerun.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}" || exit 1
if (( $# < 2 )); then
  echo "Usage: sbatch sync_cohorts.sbatch <hub-repo> <run-root> [<run-root> ...]" >&2
  exit 2
fi
repo="$1"
shift

failed=()
for root in "$@"; do
  name=$(basename "$root")
  gpu_job=$(cat "$root/.fastgs-sync/last_gpu_job" 2>/dev/null || echo unknown)
  echo "=== $name"
  "${FASTGS_SYNC_PYTHON:-python3}" -B -u ObjaverseRenderer/sync_reconstruction.py sync \
    --run-root "$root" --views-root "$root/views" --results-root "$root/results" \
    --staging-dir "$root/.fastgs-sync/$name" --dataset-id "$name" \
    --job-id "$gpu_job" --repo "$repo" || failed+=("$name")
done
if (( ${#failed[@]} )); then
  echo "Failed: ${failed[*]}. Submit the sync again to retry." >&2
  exit 1
fi
echo "All $# sweeps are synced."
