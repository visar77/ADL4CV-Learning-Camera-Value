cd ~/ADL4CV-Learning-Camera-Value/Reconstruction-Gain-Predictor
source ~/ad4cv/.venv/bin/activate
set -o pipefail

run="runs/cluster34-ce-smooth01-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run"

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u train.py \
  --batch-size 128 \
  --dataset data/cluster_34/complete-34-psnr.jsonl \
  --views-root data/cluster_34/views \
  --features data/cluster_34/lvsm/features.pt \
  --loss softmax-ce \
  --label-smoothing 0.1 \
  --device cpu \
  --output "$run/model.pt" 2>&1 | tee "$run/train.log" && \
python evaluate.py \
  --checkpoint "$run/model.pt" \
  --device cpu \
  --output "$run/test.json"