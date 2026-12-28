#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
python_bin="${PREDICTOR_PYTHON:-python}"
if [[ -z "${PREDICTOR_PYTHON:-}${CONDA_PREFIX:-}${VIRTUAL_ENV:-}" && -x "$HOME/ad4cv/.venv/bin/python" ]]; then
  python_bin="$HOME/ad4cv/.venv/bin/python"
fi

data="${TRAIN_DATA_DIR:-data/fastgs-all}"
run="${TRAIN_RUN_DIR:-runs/fastgs-all-ce-jitter-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$run"
exec 9>"$run/.train.lock"
if ! flock -n 9; then
  echo "Another training process is using $run" >&2
  exit 1
fi

options=()
if [[ -n "${LVSM_CHECKPOINT:-}" ]]; then
  options+=(--lvsm-checkpoint "$LVSM_CHECKPOINT")
fi
if [[ -f "$run/model.resume.pt" ]]; then
  options+=(--resume)
elif [[ -e "$run/model.pt" ]]; then
  echo "Choose a fresh TRAIN_RUN_DIR. $run already contains a model without jitter resume state." >&2
  exit 1
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

"$python_bin" -u train.py \
  --batch-size 128 \
  --dataset "$data/all-psnr.jsonl" \
  --views-root "$data/views" \
  --features "$data/features.pt" \
  --loss softmax-ce \
  --label-smoothing 0.10 \
  --dropout 0.20 \
  --validation-metric rps \
  --epochs "${TRAIN_EPOCHS:-100}" \
  --pose-jitter-degrees 1.5 \
  --lvsm-device "${LVSM_DEVICE:-cuda}" \
  --jitter-candidate-batch-size "${JITTER_CANDIDATE_BATCH_SIZE:-1}" \
  --device cpu \
  --output "$run/model.pt" "${options[@]}" 2>&1 | tee -a "$run/train.log" && \
"$python_bin" evaluate.py \
  --checkpoint "$run/model.pt" \
  --device cpu \
  --output "$run/test.json"
