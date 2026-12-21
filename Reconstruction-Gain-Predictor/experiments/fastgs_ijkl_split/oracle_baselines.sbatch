#!/usr/bin/env bash
#SBATCH --job-name=oracle-baselines
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=06:00:00
#SBATCH --output=oracle-baselines-%j.out

# Inputs for two comparisons with the best model of RESULTS.md (hl_reg_wide):
#   1. candidate_dinov3.py  DINOv3 encodings of every candidate image -> $out/candidate-dinov3/candidate-dinov3.pt
#   2. fisherrf_scores.py   FisherRF scores on the saved bases of sweeps I-L -> $out/fisherrf-scores.jsonl
# Both resume when resubmitted. A failing step does not stop the other; the job fails if either failed.
#
# Once, on the login node, from Reconstruction-Gain-Predictor (downloads FisherRF if no checkout is found):
#   bash experiments/fastgs_ijkl_split/oracle_baselines.sbatch --prepare
# Then:
#   sbatch experiments/fastgs_ijkl_split/oracle_baselines.sbatch
# Variables: FISHERRF_DIR (FisherRF checkout), FISHERRF_LIMIT (score only N contexts, smoke test),
# FASTGS_SCRATCH_ROOT, DA3_RUNTIME. Copy $out/candidate-dinov3/candidate-dinov3.pt and $out/fisherrf-scores.jsonl
# to data/fastgs-ijkl-full/ on the workstation.
set -eo pipefail
scratch="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
out="$scratch/fastgs-ijkl"
runtime="${DA3_RUNTIME:-$scratch/da3-runtime-1.1}"
revision=b74732812b295189f230a192418375f56cec3bd6
find_fisherrf() {
  for candidate in "${FISHERRF_DIR:-}" "$HOME/project/ADL4CV-Learning-Camera-Value/FisherRF" "$scratch/FisherRF"; do
    if [[ -n "$candidate" && -s "$candidate/active/H_reg.py" && -s "$candidate/diff/setup.py" &&
          -s "$candidate/submodules/diff-gaussian-rasterization/setup.py" ]]; then
      echo "$candidate"; return
    fi
  done
}

if [[ "${1:-}" == --prepare ]]; then
  fisherrf="$(find_fisherrf)"
  if [[ -z "$fisherrf" ]]; then
    fisherrf="$scratch/FisherRF"
    git clone --recursive https://github.com/JiangWenPL/FisherRF.git "$fisherrf"
    git -C "$fisherrf" checkout --quiet "$revision"
    git -C "$fisherrf" submodule update --init --recursive
  fi
  test "$(git -C "$fisherrf" rev-parse HEAD)" = "$revision" || { echo "$fisherrf is not at $revision" >&2; exit 1; }
  echo "FisherRF checkout: $fisherrf"
  bash da3_geometry/check_runtime.sh "$runtime" dinov3
  echo "Ready. Submit: sbatch experiments/fastgs_ijkl_split/oracle_baselines.sbatch"
  exit 0
fi

cd "${SLURM_SUBMIT_DIR:?Submit from Reconstruction-Gain-Predictor}"
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate adl4cv-learning
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p "$out"
nvidia-smi --query-gpu=name,memory.total --format=csv
status=0

echo "== 1. Candidate images through DINOv3"
if bash da3_geometry/check_runtime.sh "$runtime" dinov3; then
  python -u experiments/fastgs_ijkl_split/candidate_dinov3.py --scratch "$scratch" --runtime "$runtime" \
    --output "$out/candidate-dinov3" || status=1
else
  status=1
fi

echo "== 2. FisherRF"
fisherrf="$(find_fisherrf)"
if [[ -z "$fisherrf" ]]; then
  echo "No FisherRF checkout. Run this script with --prepare on the login node." >&2
  exit 1
fi
# The project setup may not have built FisherRF's two rasterizers. Build them into a private folder then,
# so the shared environment stays unchanged.
extensions="$scratch/fisherrf-extensions/$revision"
export PYTHONPATH="$extensions${PYTHONPATH:+:$PYTHONPATH}"
check='import torch; from diff_gaussian_rasterization import _C as a; from modified_diff_gaussian_rasterization import _C as b
p = torch.rand(64, 3, device="cuda"); m = torch.eye(4, device="cuda")
assert a.mark_visible(p, m, m).shape == (64,) and b.mark_visible(p, m, m).shape == (64,)'
if ! python -c "$check" 2>/dev/null; then
  echo "Building FisherRF's rasterizers into $extensions"
  node_name="${SLURMD_NODENAME:-$(hostname -s)}"
  export TMPDIR="/scratch/${node_name,,}/$USER/fisherrf-build/${SLURM_JOB_ID:-manual}"
  mkdir -p "$TMPDIR" "$extensions"
  export CUDA_HOME="$CONDA_PREFIX" CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-cc"
  export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++" TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=8
  for extension in "$fisherrf/submodules/diff-gaussian-rasterization" "$fisherrf/diff"; do
    python -m pip install --no-build-isolation --no-deps --no-index --no-cache-dir --target "$extensions" \
      --upgrade "$extension"
  done
  python -c "$check"
fi
if [[ -n "${FISHERRF_LIMIT:-}" ]]; then
  limit=(--limit "$FISHERRF_LIMIT")
fi
python -u experiments/fastgs_ijkl_split/fisherrf_scores.py --scratch "$scratch" --fisherrf "$fisherrf" \
  --output "$out/fisherrf-scores.jsonl" "${limit[@]}" || status=1
exit $status
