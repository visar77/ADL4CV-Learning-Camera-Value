#!/usr/bin/env bash
# Provision an isolated DA3 runtime using the current predictor Python (torch already installed).
# With a second argument "dinov3", also install pinned transformers into RUNTIME/hf_deps and download
# the gated DINOv3 ViT-L/16 weights into RUNTIME/dinov3. That needs a Hugging Face login with the
# DINOv3 licence accepted (huggingface-cli login once, or HF_TOKEN in the environment).
set -eo pipefail
runtime="${1:?Usage: bash da3_geometry/prepare.sh RUNTIME_DIRECTORY}"
extra="${2:-}"
if [[ -n "$extra" && "$extra" != dinov3 ]]; then
  echo "Unknown option $extra (only: dinov3)" >&2; exit 1
fi
python_bin="${PREDICTOR_PYTHON:-python}"
"$python_bin" -c 'import torch, numpy, PIL'
mkdir -p "$runtime/model"
revision=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
# The scratch cleanup deletes the empty .git/refs folders, which breaks the checkout (see check_runtime.sh).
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
if [[ "$extra" == dinov3 ]]; then
  "$python_bin" -m pip install --upgrade --target "$runtime/hf_deps" --no-deps \
    transformers==4.57.6 huggingface-hub==0.36.0 tokenizers==0.22.1 regex==2025.11.3 requests==2.32.5 \
    urllib3==2.5.0 idna==3.11 certifi==2025.11.12 charset-normalizer==3.4.4 hf-xet==1.2.0 fsspec==2025.10.0 \
    filelock==3.20.0 packaging==25.0 typing-extensions==4.15.0 PyYAML==6.0.2 tqdm==4.67.1 safetensors==0.8.0
  # Hugging Face hides checksums of gated files, so the pinned commit fixes the download and the
  # SHA-256 of the first download is recorded and checked on every later run and by tokens.py.
  dino="$runtime/dinov3/model.safetensors"
  if [[ ! -s "$dino.sha256" ]]; then
    PYTHONPATH="$runtime/hf_deps" "$python_bin" -c 'import sys; from huggingface_hub import snapshot_download
snapshot_download("facebook/dinov3-vitl16-pretrain-lvd1689m", revision="ea8dc2863c51be0a264bab82070e3e8836b02d51",
                  local_dir=sys.argv[1], allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])' \
      "$runtime/dinov3"
    test "$(stat -c %s "$dino")" = 1212559808 || { echo "Unexpected DINOv3 weight size" >&2; exit 1; }
    sha256sum "$dino" | cut -d" " -f1 > "$dino.sha256"
  fi
  echo "$(cat "$dino.sha256")  $dino" | sha256sum --check --status \
    || { echo "DINOv3 weights differ from the recorded checksum" >&2; exit 1; }
  PYTHONPATH="$runtime/hf_deps" "$python_bin" -c 'from transformers import DINOv3ViTModel'
  echo "DINOv3 ready at $runtime/dinov3"
fi
echo "DA3 runtime ready at $runtime"
