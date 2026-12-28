#!/usr/bin/env bash
# Repair and verify a DA3 runtime from prepare_da3.sh in seconds, before any GPU work. Needs the predictor
# environment. Usage: bash baselines/geometry/check_da3.sh RUNTIME_DIRECTORY
#
# The scratch cleanup deletes empty folders. In the pinned, detached checkout .git/refs holds no files,
# so it disappears and git then reports "not a git repository". Recreating it is lossless: HEAD holds the
# commit itself. The .keep files stop the folders from being empty.
set -eo pipefail
runtime="${1:?Usage: bash baselines/geometry/check_da3.sh RUNTIME_DIRECTORY}"
python_bin="${PREDICTOR_PYTHON:-python}"
git_dir="$runtime/source/.git"
revision=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4  # SOURCE_REV in da3.py
fail() { echo "DA3 runtime $runtime: $1 On the login node: $2" >&2; exit 1; }
rebuild="mv $runtime/source $runtime/source.old; bash baselines/geometry/prepare_da3.sh $runtime"

[[ -s "$git_dir/HEAD" && -d "$git_dir/objects" ]] || fail "source checkout is missing or incomplete." "$rebuild"
[[ -d "$git_dir/refs" ]] || echo "Restoring $git_dir/refs (removed by the scratch cleanup)"
mkdir -p "$git_dir/refs/heads" "$git_dir/refs/tags"
touch "$git_dir/refs/heads/.keep" "$git_dir/refs/tags/.keep"
found=$(git -C "$runtime/source" rev-parse HEAD) || fail "source is not a valid git checkout." "$rebuild"
[[ "$found" == "$revision" ]] || fail "source is at $found, expected $revision." "$rebuild"
[[ -s "$runtime/model/model.safetensors" ]] || fail "DA3 weights are missing." "bash baselines/geometry/prepare_da3.sh $runtime"
PYTHONPATH="$runtime/deps:$runtime/source/src" "$python_bin" -c \
  'from depth_anything_3.model.da3 import DepthAnything3Net; import safetensors' \
  || fail "DA3 does not import." "$rebuild"
echo "DA3 runtime OK: $runtime"
