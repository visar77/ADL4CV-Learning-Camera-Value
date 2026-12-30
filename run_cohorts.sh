#!/usr/bin/env bash
# Reconstruct cohorts M-R (600 objects) and sync them to the Hub in one job at the end.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

sweeps=(fastgs-new100-{m,n,o,p,q,r}-20261230)
hub_repo=NiklasKoch/reconstruction_gains
partition=rtx_5090
env_python="$HOME/miniforge3/envs/adl4cv-learning/bin/python"

usage() {
  cat <<HELP
Usage: bash run_cohorts.sh [reconstruct | faces | sync | --help]

Run on the cluster login node, one step after the other:
  reconstruct  (default) Prepare all sweeps, then queue one GPU job per sweep.
               Nothing is uploaded. Run it again after the jobs have ended to
               finish objects that were cut off by the six-hour limit.
  faces        Queue the six cube-face test views needed for 14-view labels
               (one array job, one task per sweep). Run it again to resume.
  sync         Queue one CPU job that uploads every sweep to $hub_repo.
               Needs huggingface_hub: activate that environment or set
               FASTGS_SYNC_PYTHON.

A step refuses to start while jobs of these sweeps are queued or running.
Sweeps: ${sweeps[*]}
HELP
}

if (( $# > 1 )); then usage >&2; exit 2; fi
action="${1:-reconstruct}"
case "$action" in
  --help) usage; exit 0 ;;
  reconstruct|faces|sync) ;;
  *) usage >&2; exit 2 ;;
esac

# Same job names as submit_reconstruction_sync.py, so both launchers see each other's jobs.
run_roots=()
job_keys=()
active_names=fastgs-face-views,fastgs-sync-cohorts
for sweep in "${sweeps[@]}"; do
  line=$(FASTGS_SWEEP="$sweep" PYTHONPATH=ObjaverseRenderer "$env_python" -B -c '
import hashlib, orchestrator
root = str(orchestrator.CONFIG["run_root"])
print(hashlib.sha256(root.encode()).hexdigest()[:16], root)')
  job_keys+=("${line%% *}")
  run_roots+=("${line#* }")
  active_names+=",fastgs-batch-${line%% *},fastgs-sync-${line%% *}"
done

active=$(squeue --noheader --user="$USER" --name="$active_names" --format='%i %j %T')
if [[ -n "$active" ]]; then
  printf 'Jobs for these sweeps are still queued or running:\n%s\n' "$active" >&2
  exit 1
fi
mkdir -p logs

if [[ "$action" != reconstruct ]]; then
  for root in "${run_roots[@]}"; do
    if [[ ! -d "$root/views" || ! -d "$root/results" ]]; then
      echo "No reconstructions in $root yet. Run the reconstruct step first." >&2
      exit 1
    fi
  done
fi

case "$action" in
  reconstruct)
    # Prepare everything before queueing anything, so a failed download queues no jobs.
    pids=()
    for sweep in "${sweeps[@]}"; do
      FASTGS_SWEEP="$sweep" bash prepare_reconstruction.sh >"logs/prepare-$sweep.log" 2>&1 &
      pids+=("$!")
    done
    echo "Preparing ${#sweeps[@]} sweeps (GLB downloads); logs in logs/prepare-<sweep>.log"
    failed=0
    for i in "${!sweeps[@]}"; do
      if ! wait "${pids[i]}"; then
        echo "Preparation of ${sweeps[i]} failed:" >&2
        tail -n 5 "logs/prepare-${sweeps[i]}.log" >&2
        failed=1
      fi
    done
    if (( failed )); then
      echo "No jobs were queued. Run the same command again to retry." >&2
      exit 1
    fi
    for i in "${!sweeps[@]}"; do
      job=$(FASTGS_SWEEP="${sweeps[i]}" FASTGS_PIPELINED=1 sbatch --parsable --export=ALL \
        --job-name="fastgs-batch-${job_keys[i]}" reconstruct.sbatch)
      job="${job%%;*}"
      mkdir -p "${run_roots[i]}/.fastgs-sync"
      echo "$job" > "${run_roots[i]}/.fastgs-sync/last_gpu_job"
      echo "GPU job $job: ${sweeps[i]}"
    done
    ;;
  faces)
    job=$(sbatch --parsable --array="0-$(( ${#run_roots[@]} - 1 ))%4" face_views.sbatch "${run_roots[@]}")
    echo "Face-view array job ${job%%;*} for ${#run_roots[@]} sweeps"
    ;;
  sync)
    if ! FASTGS_SYNC_PYTHON=$(command -v "${FASTGS_SYNC_PYTHON:-python}"); then
      echo "Activate the Hugging Face Python environment or set FASTGS_SYNC_PYTHON." >&2
      exit 1
    fi
    export FASTGS_SYNC_PYTHON
    # Check the Hub login now instead of inside the queued job.
    PYTHONPATH=ObjaverseRenderer "$FASTGS_SYNC_PYTHON" -B -c '
import sys
from huggingface_hub import HfApi
import sync_reconstruction_hub
if not HfApi().repo_info(sys.argv[1], repo_type="dataset").private:
    raise SystemExit(f"{sys.argv[1]} is not private; the sync would refuse to upload.")' "$hub_repo"
    job=$(sbatch --parsable --export=ALL --partition="$partition" sync_cohorts.sbatch \
      "$hub_repo" "${run_roots[@]}")
    echo "Sync job ${job%%;*} for ${#run_roots[@]} sweeps: logs/fastgs-sync-cohorts_${job%%;*}.out"
    ;;
esac
