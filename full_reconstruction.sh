#!/usr/bin/env bash
# Full (from-scratch) reconstructions of 10 fastgs-new100-l objects on a 300-view lattice.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export FASTGS_SWEEP=full-reconstruction-inference-set
hub_repo=NiklasKoch/reconstruction_gains
partition=rtx_5090

usage() {
  cat <<HELP
Usage: bash full_reconstruction.sh [--local-test | --help]

Without arguments (cluster login node): download the 10 objects, then submit
  1. a GPU job: 10 objects x 3 experiments, each with a base and 10 candidates
     trained from scratch for 30k iterations (330 in total), scored on 14 views;
  2. a sync job after it, also after a timeout, that uploads views and scores to
     $hub_repo under runs/$FASTGS_SWEEP/.
Run it again once both jobs have ended to resume; finished work is kept.

--local-test   On this computer: one object, one experiment, the base and two
               candidates, then pack the upload without sending it.

FASTGS_GPU_TIME      GPU job time limit (default 06:00:00)
FASTGS_SYNC_PYTHON   Python with huggingface_hub (default: python)
FULL_RECON_LOCAL_ROOT  Local test folder (default ~/adl4cv/full-reconstruction-local)
Settings: ObjaverseRenderer/sweeps/$FASTGS_SWEEP.json
HELP
}

prepare() {
  # Its closing hint names reconstruct.sbatch, which would use the short 3k candidate runs.
  bash prepare_reconstruction.sh | grep -v '^Submit from the repository root'
}

case "${1:-}" in
  --help) usage; exit 0 ;;
  --local-test)
    export FASTGS_RUN_ROOT="${FULL_RECON_LOCAL_ROOT:-$HOME/adl4cv/full-reconstruction-local}"
    prepare
    # redundancy-1 reuses the base, so asking for it trains the base.
    bash full_reconstruction.sbatch Plasma_Barrel_LP furthest_8_seed_77 redundancy-1 blindspot-1 random-1
    "$HOME/miniforge3/envs/adl4cv-learning/bin/python" -B ObjaverseRenderer/sync_reconstruction.py stage \
      --run-root "$FASTGS_RUN_ROOT" --views-root "$FASTGS_RUN_ROOT/views" --results-root "$FASTGS_RUN_ROOT/results" \
      --staging-dir "$FASTGS_RUN_ROOT/.fastgs-sync/$FASTGS_SWEEP" --dataset-id "$FASTGS_SWEEP" --job-id local
    echo "Local test passed. Nothing was uploaded. Output: $FASTGS_RUN_ROOT"
    exit 0 ;;
  "") ;;
  *) usage >&2; exit 2 ;;
esac

# Check the Hub login now, not after hours of training.
if ! FASTGS_SYNC_PYTHON=$(command -v "${FASTGS_SYNC_PYTHON:-python}"); then
  echo "Activate the Hugging Face Python environment or set FASTGS_SYNC_PYTHON." >&2
  exit 1
fi
export FASTGS_SYNC_PYTHON
PYTHONPATH=ObjaverseRenderer "$FASTGS_SYNC_PYTHON" -B - "$hub_repo" <<'PY'
import sys
from huggingface_hub import HfApi
import sync_reconstruction_hub
api = HfApi()
api.whoami()
if not api.repo_info(sys.argv[1], repo_type='dataset').private:
    raise SystemExit(f'{sys.argv[1]} is not private; the sync would refuse to upload.')
PY
if [[ -n "$(squeue -h -u "$USER" -n full-recon,full-recon-sync -o %i)" ]]; then
  echo "A full-recon job is still queued or running (see squeue). Submit again once it has ended." >&2
  exit 1
fi

prepare
run_root=$("$HOME/miniforge3/envs/adl4cv-learning/bin/python" -B -c \
  'import sys; sys.path.insert(0, "ObjaverseRenderer"); import orchestrator; print(orchestrator.CONFIG["run_root"])')
mkdir -p logs
gpu_job=$(sbatch --parsable --export=ALL --partition="$partition" \
  --time="${FASTGS_GPU_TIME:-06:00:00}" full_reconstruction.sbatch)
gpu_job="${gpu_job%%;*}"
if ! sync_job=$(sbatch --parsable --export=ALL --job-name=full-recon-sync --partition="$partition" \
    --time=02:00:00 --dependency="afterany:$gpu_job" sync_reconstruction.sbatch sync \
    --run-root "$run_root" --views-root "$run_root/views" --results-root "$run_root/results" \
    --staging-dir "$run_root/.fastgs-sync/$FASTGS_SWEEP" --dataset-id "$FASTGS_SWEEP" \
    --job-id "$gpu_job" --repo "$hub_repo"); then
  echo "GPU job $gpu_job is submitted, but the sync job is not. Cancel it with: scancel $gpu_job" >&2
  exit 1
fi
echo "GPU job:  $gpu_job   log: $PWD/logs/full-recon_$gpu_job.out"
echo "Sync job: ${sync_job%%;*} (starts after it)   log: $PWD/logs/full-recon-sync_${sync_job%%;*}.out"
echo "Output:   $run_root"
echo "Hub:      $hub_repo, runs/$FASTGS_SWEEP/"
