#!/usr/bin/env bash
# Run from the cluster login node with an authenticated Hub Python environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

partition=rtx_5090
hub_repo=NiklasKoch/reconstruction_gains
sweep=fastgs-new100-l-20261212
seed=${SPHERE_SEED:-78}
count=${SPHERE_COUNT:-10}
gpu_time=${FASTGS_GPU_TIME:-06:00:00}
scratch_root=${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}
dataset_id="sphere-inference-new100-l-seed$seed-n$count"
output_root="$scratch_root/$dataset_id"
views_from="$scratch_root/$sweep/views"

if [[ $# == 1 && "$1" == --help ]]; then
  cat <<HELP
Usage: bash run_sphere_inference_sync.sh [--dry-run | --help]

Submit two Slurm jobs:
  1. GPU job: reconstruct every pose outside the training views for $count objects
     of $sweep (3 experiments each) and score all 14 test views.
     Output: $output_root
  2. Sync job (no GPU): starts when job 1 ends, also after a timeout, and uploads
     views and finished scores to $hub_repo under runs/$dataset_id/.

Once both jobs have ended, run the same command again to resume. Finished
candidates are skipped, and the next sync uploads only what changed.

--dry-run            Show the objects and experiments; submit nothing.
FASTGS_GPU_TIME      GPU job time limit (default 06:00:00)
SPHERE_SEED          Object selection seed (default 78)
SPHERE_COUNT         Number of objects (default 10)
FASTGS_SYNC_PYTHON   Python with huggingface_hub (default: python)
HELP
  exit 0
fi
dry_run=0
if [[ $# == 1 && "$1" == --dry-run ]]; then
  dry_run=1
elif (( $# )); then
  echo "Usage: bash run_sphere_inference_sync.sh [--dry-run | --help]" >&2
  exit 2
fi

env_python="${FASTGS_ENV_PYTHON:-$HOME/miniforge3/envs/adl4cv-learning/bin/python}"
command=("$env_python" -B ObjaverseRenderer/sphere_inference_orchestrator.py
  --output-root "$output_root" --sweep "$sweep" --seed "$seed" --count "$count")
if [[ -d "$views_from" ]]; then
  command+=(--views-from "$views_from")
else
  echo "No views in $views_from; the GPU job will render them."
fi

# Also stops here if the output folder holds a different selection.
"${command[@]}" --dry-run
if (( dry_run )); then
  exit 0
fi

# Check the Hub login now, not after hours of training.
if ! sync_python=$(command -v "${FASTGS_SYNC_PYTHON:-python}"); then
  echo "Activate the Hugging Face Python environment or set FASTGS_SYNC_PYTHON." >&2
  exit 1
fi
export FASTGS_SYNC_PYTHON="$sync_python"
PYTHONPATH="ObjaverseRenderer${PYTHONPATH:+:$PYTHONPATH}" "$sync_python" -B - "$hub_repo" <<'PY'
import sys
from huggingface_hub import HfApi
import sync_reconstruction_hub

api = HfApi()
api.whoami()
if not api.repo_info(sys.argv[1], repo_type="dataset").private:
    raise SystemExit(f"{sys.argv[1]} is not private; the sync would refuse to upload.")
PY

if [[ -n "$(squeue -h -u "$USER" -n "sphere-inference,sphere-inference-sync" -o %i)" ]]; then
  echo "A sphere-inference job is still queued or running (see squeue). Submit again once it has ended." >&2
  exit 1
fi

mkdir -p logs
export FASTGS_PIPELINED=1
submitted=$("${command[@]}" --submit --partition "$partition" --time "$gpu_time")
echo "$submitted"
gpu_job=$(sed -n 's/^Submitted job \([0-9][0-9]*\);.*/\1/p' <<< "$submitted")
if [[ -z "$gpu_job" ]]; then
  echo "Could not read the GPU job ID, so no sync job was submitted." >&2
  exit 1
fi

if ! sync_job=$(sbatch --parsable --export=ALL --job-name=sphere-inference-sync \
    --partition="$partition" --time=02:00:00 --dependency="afterany:$gpu_job" \
    sync_reconstruction.sbatch sync \
    --run-root "$output_root" --views-root "$output_root/views" --results-root "$output_root/results" \
    --staging-dir "$output_root/.fastgs-sync/$dataset_id" \
    --dataset-id "$dataset_id" --job-id "$gpu_job" --repo "$hub_repo"); then
  echo "GPU job $gpu_job is submitted, but the sync job is not. Cancel it with: scancel $gpu_job" >&2
  exit 1
fi
echo "Sync job: ${sync_job%%;*} (starts after job $gpu_job ends)"
echo "GPU log:  $output_root/logs/sphere-inference_$gpu_job.out"
echo "Sync log: $PWD/logs/sphere-inference-sync_${sync_job%%;*}.out"
echo "Hub:      $hub_repo, runs/$dataset_id/"
