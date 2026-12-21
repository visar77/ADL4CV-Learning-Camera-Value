#!/usr/bin/env bash
# Repair and verify a DA3 runtime from prepare.sh in seconds, before any GPU work. Needs the predictor
# environment. Usage: bash da3_geometry/check_runtime.sh RUNTIME_DIRECTORY [dinov3]
#
# The scratch cleanup deletes empty folders. In the pinned, detached checkout .git/refs holds no files,
# so it disappears and git then reports "not a git repository". Recreating it is lossless: HEAD holds the
# commit itself. The .keep files stop the folders from being empty.
set -eo pipefail
runtime="${1:?Usage: bash da3_geometry/check_runtime.sh RUNTIME_DIRECTORY [dinov3]}"
python_bin="${PREDICTOR_PYTHON:-python}"
git_dir="$runtime/source/.git"
revision=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4  # SOURCE_REV in backbone.py
fail() { echo "DA3 runtime $runtime: $1 On the login node: $2" >&2; exit 1; }
rebuild="mv $runtime/source $runtime/source.old; bash da3_geometry/prepare.sh $runtime dinov3"

[[ -s "$git_dir/HEAD" && -d "$git_dir/objects" ]] || fail "source checkout is missing or incomplete." "$rebuild"
[[ -d "$git_dir/refs" ]] || echo "Restoring $git_dir/refs (removed by the scratch cleanup)"
mkdir -p "$git_dir/refs/heads" "$git_dir/refs/tags"
touch "$git_dir/refs/heads/.keep" "$git_dir/refs/tags/.keep"
found=$(git -C "$runtime/source" rev-parse HEAD) || fail "source is not a valid git checkout." "$rebuild"
[[ "$found" == "$revision" ]] || fail "source is at $found, expected $revision." "$rebuild"
[[ -s "$runtime/model/model.safetensors" ]] || fail "DA3 weights are missing." "bash da3_geometry/prepare.sh $runtime dinov3"
PYTHONPATH="$runtime/deps:$runtime/source/src" "$python_bin" -c \
  'from depth_anything_3.model.da3 import DepthAnything3Net; import safetensors' \
  || fail "DA3 does not import." "$rebuild"
if [[ "${2:-}" == dinov3 ]]; then
  for file in config.json model.safetensors model.safetensors.sha256; do
    [[ -s "$runtime/dinov3/$file" ]] || fail "dinov3/$file is missing." "bash da3_geometry/prepare.sh $runtime dinov3"
  done
  PYTHONPATH="$runtime/hf_deps" "$python_bin" -c 'from transformers import DINOv3ViTModel' \
    || fail "DINOv3 does not import." "bash da3_geometry/prepare.sh $runtime dinov3"
fi
echo "DA3 runtime OK: $runtime"
