#!/usr/bin/env bash
# Provision an isolated DA3 runtime using the current predictor Python (torch already installed).
set -eo pipefail
runtime="${1:?Usage: bash baselines/geometry/prepare_da3.sh RUNTIME_DIRECTORY}"
python_bin="${PREDICTOR_PYTHON:-python}"
"$python_bin" -c 'import torch, numpy, PIL'
mkdir -p "$runtime/model"
revision=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
# The scratch cleanup deletes the empty .git/refs folders, which breaks the checkout (see check_da3.sh).
if [[ -s "$runtime/source/.git/HEAD" ]]; then
  mkdir -p "$runtime/source/.git/refs/heads" "$runtime/source/.git/refs/tags"
fi
if [[ ! -d "$runtime/source/.git" ]]; then
  git init -q "$runtime/source"
fi
if ! git -C "$runtime/source" cat-file -e "$revision^{commit}" 2>/dev/null; then
  git -C "$runtime/source" fetch --depth 1 https://github.com/ByteDance-Seed/Depth-Anything-3.git "$revision"
fi
git -C "$runtime/source" checkout --quiet --detach "$revision"
touch "$runtime/source/.git/refs/heads/.keep" "$runtime/source/.git/refs/tags/.keep"
"$python_bin" -m pip install --upgrade --target "$runtime/deps" --no-deps \
  omegaconf==2.3.0 antlr4-python3-runtime==4.9.3 PyYAML==6.0.2 addict==2.4.0 \
  safetensors==0.8.0 einops==0.8.2 tqdm==4.67.1 opencv-python-headless==4.11.0.86
weights="$runtime/model/model.safetensors"
checksum=739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64
check_weights() { echo "$checksum  $1" | sha256sum --check --status; }
if [[ ! -f "$weights" ]] || ! check_weights "$weights"; then
  curl -fL --retry 3 -o "$weights.part" \
    https://huggingface.co/depth-anything/DA3-LARGE-1.1/resolve/0e109ae307c5982f319a67cf6f9f99ccdc0ec97c/model.safetensors
  check_weights "$weights.part"
  mv "$weights.part" "$weights"
fi
PYTHONPATH="$runtime/deps:$runtime/source/src" "$python_bin" -c 'from depth_anything_3.model.da3 import DepthAnything3Net; import safetensors'
echo "DA3 runtime ready at $runtime"
