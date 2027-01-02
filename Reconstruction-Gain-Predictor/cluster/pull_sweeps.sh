#!/usr/bin/env bash
# Download the sweeps of the benchmark from the private Hub dataset. Run from Reconstruction-Gain-Predictor.
#   bash cluster/pull_sweeps.sh                      all sweeps of baselines/build_data.py
#   bash cluster/pull_sweeps.sh fastgs-new100-{m,n,o,p,q}-20261230      only these
# Needs zstd, huggingface_hub and a login that can read the dataset. Unchanged objects are not downloaded again, so the same
# command resumes and updates. Result: $PULL_ROOT/<sweep>/current/{results,views}, default data/fastgs-all/hf.
# On the cluster (only if run folders are gone from scratch): PULL_ROOT=/scratch/vc15/$USER/hub bash cluster/pull_sweeps.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PREDICTOR_PYTHON:-python}"
root="${PULL_ROOT:-data/fastgs-all/hf}"
if (( $# == 0 )); then
  sweeps=$("$python_bin" -c 'from baselines.build_data import SWEEPS; print("\n".join(SWEEPS))')
  mapfile -t names <<<"$sweeps"
  set -- "${names[@]}"
fi
failed=()
for sweep in "$@"; do
  echo "=== $sweep"
  "$python_bin" -B ../ObjaverseRenderer/sync_reconstruction.py pull --repo NiklasKoch/reconstruction_gains \
    --dataset-id "$sweep" --destination "$root/$sweep" || failed+=("$sweep")
done
if (( ${#failed[@]} )); then
  echo "Failed: ${failed[*]}. Run the same command again." >&2
  exit 1
fi
echo "All $# sweeps are in $root."
