#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source "$HOME/ad4cv/.venv/bin/activate"

data="data/fastgs-all"
run="runs/fastgs-all-ce-smooth01-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run"

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u train.py \
  --batch-size 128 \
  --dataset "$data/all-psnr.jsonl" \
  --views-root "$data/views" \
  --features "$data/features.pt" \
  --loss softmax-ce \
  --label-smoothing 0.2 \
  --device cpu \
  --output "$run/model.pt" 2>&1 | tee "$run/train.log" && \
python evaluate.py \
  --checkpoint "$run/model.pt" \
  --device cpu \
  --output "$run/test.json"
