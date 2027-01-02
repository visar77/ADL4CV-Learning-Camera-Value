#!/usr/bin/env bash
#SBATCH --job-name=vin-nbv
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=06:00:00
#SBATCH --output=vin-nbv-%j.out

# VIN-NBV baseline, from Reconstruction-Gain-Predictor. Needs vin-inputs-rules.pt (python -m baselines.vin_nbv.inputs, on the workstation) in $data.
# Labels follow src/data/gain_rules.py. Earlier runs are in $data/vin-nbv/run and run-200 and are not comparable.
#   bash baselines/vin_nbv/vin_nbv.sbatch --check    login node: input files and DA3 runtime; no GPU
#   sbatch baselines/vin_nbv/vin_nbv.sbatch          clouds, then seed 77; resubmit to resume
#   VIN_EPOCHS=200 sbatch baselines/vin_nbv/vin_nbv.sbatch    the schedule used in BASELINES.md, into $data/vin-nbv/run-rules-200
#   VIN_TARGET=rri sbatch baselines/vin_nbv/vin_nbv.sbatch    their own target and exact depth, 3 seeds, into run-<...>-rri-exact
#       needs vin-inputs.pt (inputs --for-rri), $data/rri/rri-labels.pt and clouds-exact of baselines/rri/rri.sbatch
# Variables: VIN_TARGET (psnr, rri), VIN_DEPTH (da3, exact; default exact for rri), VIN_EPOCHS, FASTGS_SCRATCH_ROOT, DA3_RUNTIME, MIN_FREE_GB. Result: $data/vin-nbv/run-rules/scores.pt
set -eo pipefail
if [[ "${1:-}" != --check ]]; then
  cd "${SLURM_SUBMIT_DIR:?Submit from Reconstruction-Gain-Predictor}"
fi
scratch="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
data="$scratch/fastgs-ijkl"
runtime="${DA3_RUNTIME:-$scratch/da3-runtime-1.1}"
epochs="${VIN_EPOCHS:-60}"
target="${VIN_TARGET:-psnr}"
run="$data/vin-nbv/run"
inputs="$data/vin-inputs.pt"
if [[ "$target" != rri ]]; then
  run="$run-rules"
  inputs="$data/vin-inputs-rules.pt"
fi
if [[ "$epochs" != 60 ]]; then
  run="$run-$epochs"
fi
if [[ "$target" == rri ]]; then
  depth="${VIN_DEPTH:-exact}"
  run="$run-rri"
else
  depth="${VIN_DEPTH:-da3}"
fi
if [[ "$target" != psnr && "$target" != rri ]] || [[ "$depth" != da3 && "$depth" != exact ]]; then
  echo "VIN_TARGET must be psnr or rri, VIN_DEPTH da3 or exact." >&2
  exit 2
fi
clouds="$data/vin-nbv/clouds"
if [[ "$depth" == exact ]]; then
  clouds="$clouds-exact"
  run="$run-exact"
fi
extra=()
if [[ "$target" == rri ]]; then
  extra=(--rri-labels "$data/rri/rri-labels.pt")
fi
if [[ "$depth" == exact && ! -s "$clouds/spec.json" ]] || [[ "$target" == rri && ! -s "$data/rri/rri-labels.pt" ]]; then
  echo "Run baselines/rri/rri.sbatch first: exact clouds or RRI labels are missing." >&2
  exit 1
fi
for file in "$data/all-psnr.jsonl" "$inputs" "$runtime/model/model.safetensors"; do
  if [[ ! -s "$file" ]]; then
    echo "Missing $file" >&2
    exit 1
  fi
done
free_gb=$(df --output=avail -BG "$data" | tail -1 | tr -dc 0-9)
echo "Free space at $data: ${free_gb} GB"
if [[ ! -f "$clouds/spec.json" ]] && (( free_gb < ${MIN_FREE_GB:-8} )); then
  echo "Less than ${MIN_FREE_GB:-8} GB free at $data. The clouds need about 3 to 5 GB." >&2
  exit 1
fi

source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate "${DA3_ENV:-adl4cv-learning}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
bash cluster/check_runtime.sh "$runtime"
if [[ "${1:-}" == --check ]]; then
  exec python -c 'import baselines.vin_nbv.depth, baselines.vin_nbv.train; print("Ready to submit.")'
fi

views=()
if [[ -d "$data/views" ]]; then
  views=(--views-root "$data/views")
fi
if [[ "$depth" == da3 ]]; then
  python -u -m baselines.vin_nbv.depth --dataset "$data/all-psnr.jsonl" "${views[@]}" --inputs "$inputs" \
    --runtime "$runtime" --output "$clouds"
fi
python -u -m baselines.vin_nbv.train --inputs "$inputs" --clouds "$clouds" "${extra[@]}" \
  --epochs "$epochs" --output "$run"
