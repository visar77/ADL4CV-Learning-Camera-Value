#!/usr/bin/env bash
# Run from the cluster login node with an authenticated Hub Python environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export_partition=rtx_5090
dataset_id=fastgs-100
hub_repo=NiklasKoch/reconstruction_gains

if [[ $# == 1 && "$1" == --help ]]; then
  cat <<EOF
Usage: bash run_reconstruction_sync.sh

Prepare the configured sweep and submit reconstruction and Hugging Face sync.
The sync job runs on $export_partition with zero GPUs after reconstruction exits,
including on timeout. It publishes to $hub_repo under runs/$dataset_id/.
After both jobs finish, run the same command to resume the sweep.

Run on the cluster login node. Activate a Python environment with
huggingface_hub installed or set FASTGS_SYNC_PYTHON to its interpreter path.
Authenticate with a Hub account that can write to the dataset.
EOF
  exit 0
fi
if (( $# )); then
  printf 'Usage: bash run_reconstruction_sync.sh [--help]\n' >&2
  exit 2
fi

if ! sync_python=$(command -v "${FASTGS_SYNC_PYTHON:-python}"); then
  printf 'Activate the Hugging Face Python environment or set FASTGS_SYNC_PYTHON.\n' >&2
  exit 1
fi
export FASTGS_SYNC_PYTHON="$sync_python"
PYTHONPATH="ObjaverseRenderer${PYTHONPATH:+:$PYTHONPATH}" \
  "$sync_python" -B -c 'import sync_reconstruction_hub'

bash prepare_reconstruction.sh
exec "$sync_python" -B submit_reconstruction_sync.py \
  --cpu-partition "$export_partition" \
  --repo "$hub_repo" \
  --dataset-id "$dataset_id"
