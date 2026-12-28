#!/usr/bin/env bash
#SBATCH --job-name=fisherrf
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=06:00:00
#SBATCH --output=fisherrf-%j.out

# FisherRF scores on the saved FastGS bases of sweeps I-L, from Reconstruction-Gain-Predictor. Resumes when resubmitted.
#   bash baselines/fisherrf/fisherrf.sbatch --prepare   login node, once: download FisherRF, build and import its rasterizers
#   sbatch baselines/fisherrf/fisherrf.sbatch           builds them itself if the login node could not
# Variables: FISHERRF_DIR (FisherRF checkout), FISHERRF_LIMIT (score only N contexts), FASTGS_SCRATCH_ROOT.
# Result: $out/fisherrf-scores.jsonl. Copy it to data/fastgs-ijkl-full/ and run python -m baselines.fisherrf.collect
set -eo pipefail
scratch="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
out="$scratch/fastgs-ijkl"
revision=b74732812b295189f230a192418375f56cec3bd6
find_fisherrf() {
  for candidate in "${FISHERRF_DIR:-}" "$HOME/project/ADL4CV-Learning-Camera-Value/FisherRF" "$scratch/FisherRF"; do
    if [[ -n "$candidate" && -s "$candidate/active/H_reg.py" && -s "$candidate/diff/setup.py" &&
          -s "$candidate/submodules/diff-gaussian-rasterization/setup.py" ]]; then
      echo "$candidate"; return
    fi
  done
}

# FisherRF's two rasterizers go into a private folder, so the shared environment stays unchanged.
# Compiling needs no GPU: --prepare builds them on the login node and the job then finds them there.
extensions="$scratch/fisherrf-extensions/$revision"
export PYTHONPATH="$extensions${PYTHONPATH:+:$PYTHONPATH}"
imports='import torch; from diff_gaussian_rasterization import _C as a; from modified_diff_gaussian_rasterization import _C as b'
build_rasterizers() {
  echo "Building FisherRF's rasterizers into $extensions"
  export TMPDIR="$scratch/fisherrf-build/${SLURM_JOB_ID:-manual}"  # /tmp is a RAM disk
  mkdir -p "$TMPDIR" "$extensions"
  export CUDA_HOME="$CONDA_PREFIX" CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-cc"
  export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++" TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS="${SLURM_CPUS_PER_TASK:-1}"  # 1 on the login node: two at once ran out of memory
  for extension in submodules/diff-gaussian-rasterization diff; do
    # Build a copy, so the checkout stays clean. GCC 13 needs <cstdint> spelled out for std::uintptr_t.
    build="$TMPDIR/$(basename "$extension")"
    rm -rf "$build"
    cp -r "$fisherrf/$extension" "$build"
    rm -rf "$build/build" "$build/.git"
    sed -i '0,/#include <iostream>/s//#include <iostream>\n#include <cstdint>/' "$build/cuda_rasterizer/rasterizer_impl.h"
    python -m pip install --no-build-isolation --no-deps --no-index --no-cache-dir --target "$extensions" \
      --upgrade "$build" || return 1
  done
}
activate() {
  source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
  conda activate adl4cv-learning
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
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
  activate
  if ! python -c "$imports" 2>/dev/null && ! build_rasterizers; then
    echo "Build failed. If the compiler was \"Killed\", the login node has too little memory; the job then builds it."
  fi
  echo "Ready. Submit: sbatch baselines/fisherrf/fisherrf.sbatch"
  exit 0
fi

cd "${SLURM_SUBMIT_DIR:?Submit from Reconstruction-Gain-Predictor}"
activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p "$out"
fisherrf="$(find_fisherrf)"
if [[ -z "$fisherrf" ]]; then
  echo "No FisherRF checkout. Run this script with --prepare on the login node." >&2
  exit 1
fi
check="$imports"'
p = torch.rand(64, 3, device="cuda"); m = torch.eye(4, device="cuda")
assert a.mark_visible(p, m, m).shape == (64,) and b.mark_visible(p, m, m).shape == (64,)'
if ! python -c "$check" 2>/dev/null; then
  build_rasterizers
  python -c "$check"
fi
limit=()
if [[ -n "${FISHERRF_LIMIT:-}" ]]; then
  limit=(--limit "$FISHERRF_LIMIT")
fi
python -u -m baselines.fisherrf.score --scratch "$scratch" --fisherrf "$fisherrf" \
  --output "$out/fisherrf-scores.jsonl" "${limit[@]}"
