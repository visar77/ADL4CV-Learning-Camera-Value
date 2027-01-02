#!/usr/bin/env bash
# Everything from the sweeps to trained models, with fully jittered features (src/data/camera_variants.py).
# Login node, from Reconstruction-Gain-Predictor:
# If the connection drops, run them as: nohup bash cluster/jittered.sh > submit.log 2>&1 &   and follow submit.log
#   bash cluster/jittered.sh --check    check sweeps, weights, environment and disk space; submits nothing
#   bash cluster/jittered.sh            build the benchmark (a few minutes), then submit one job:
#       1. features: DA3, LVSM and DINOv3 on all contexts with true and with jittered cameras, by WORKERS processes on one GPU
#       2. training: hl_reg_wide and per_view, each also with DA3 only, then the pose baselines
# Everything resumes: if the six-hour limit cuts the job off, run the same command again.
# VIN-NBV is left out. With TRAIN_VIN=1 the same command trains it afterwards on the same features (point clouds are stored).
#
# Variables: WORKERS=4 (fewer if GPU memory runs out), LVSM_DECODE=1 (for the lvsm baselines, slower), JITTER_VARIANTS=4 (jittered copies per training context), JITTER_CANDIDATE and
#   JITTER_CONTEXT (caps in lattice radii; defaults in camera_variants.py), VIN_EPOCHS=200, FASTGS_SCRATCH_ROOT (sweeps are read there),
#   JITTER_ROOT (everything new is written there, e.g. /scratch/vc17/$USER; default FASTGS_SCRATCH_ROOT), DA3_RUNTIME,
#   LVSM_CHECKPOINT, MIN_FREE_GB=40. Other caps or numbers of variants get a folder of their own.
# Result: $JITTER_ROOT/fastgs-1900/<run>/models/<model>/{scores,classes}.pt
set -eo pipefail
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  cd "${SLURM_SUBMIT_DIR:?}"
else
  cd "$(dirname "${BASH_SOURCE[0]}")/.."
fi
step="${1:-submit}"
scratch="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
runtime="${DA3_RUNTIME:-$scratch/da3-runtime-1.1}"
root="${JITTER_ROOT:-$scratch}"
export FASTGS_IJKL_DATA="$root/fastgs-1900"
lvsm="${LVSM_CHECKPOINT:-$PWD/lvsm_scene_encoder_decoder_res512.pt}"
if [[ ! -s "$lvsm" ]]; then
  lvsm="$PWD/data/weights/lvsm_scene_encoder_decoder_res512.pt"
fi
if [[ ! -s "$lvsm" ]]; then
  echo "Missing LVSM weights. Set LVSM_CHECKPOINT to lvsm_scene_encoder_decoder_res512.pt." >&2
  exit 1
fi
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate "${DA3_ENV:-adl4cv-learning}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

variants="${JITTER_VARIANTS:-4}"
candidate="${JITTER_CANDIDATE:-$(python -c 'from src.data.camera_variants import CANDIDATE_CAP; print(CANDIDATE_CAP)')}"
context="${JITTER_CONTEXT:-$(python -c 'from src.data.camera_variants import CONTEXT_CAP; print(CONTEXT_CAP)')}"
run="$FASTGS_IJKL_DATA/jitter-v$variants-candidate$candidate-context$context"
decode=()
if [[ "${LVSM_DECODE:-0}" == 1 ]]; then
  decode=(--decode)
  run="$run-decode"
fi

if [[ "$step" == submit || "$step" == --check ]]; then
  bash cluster/check_runtime.sh "$runtime" dinov3
  python -c 'import baselines.vin_nbv.train, src.features.jittered; import runpy; runpy.run_path("experiments/gain_rules/train_jittered.py")'
  if [[ "$step" == --check || -s "$FASTGS_IJKL_DATA/view-gains.pt" ]]; then  # otherwise build_data below checks them
    python -u -m baselines.build_data --scratch "$scratch" --check
  fi
  mkdir -p "$root"
  free_gb=$(df --output=avail -BG "$root" | tail -1 | tr -dc 0-9)
  echo "Free space at $root: ${free_gb} GB"
  if [[ ! -d "$run" ]] && (( free_gb < ${MIN_FREE_GB:-40} )); then
    echo "Less than ${MIN_FREE_GB:-40} GB free. Features and point clouds need about 30 GB." >&2
    exit 1
  fi
  if [[ "$step" == --check ]]; then
    echo "Ready to submit."
    exit 0
  fi
  if squeue --noheader --user "$USER" --name jittered | grep -q .; then
    echo "These jobs are already queued or running. Wait for them or cancel them first." >&2
    exit 1
  fi
  if [[ ! -s "$FASTGS_IJKL_DATA/view-gains.pt" ]]; then
    python -u -m baselines.build_data --scratch "$scratch"
  fi
  mkdir -p "$run"
  job=$(sbatch --partition=rtx_5090 --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=16 --mem=59G --time=06:00:00 --parsable \
    --export=ALL --job-name=jittered --output=jittered-%j.out cluster/jittered.sh work)
  echo "Submitted job ${job%%;*}. Results: $run/models"
  exit 0
fi

bash cluster/check_runtime.sh "$runtime" dinov3
if [[ "$step" != work ]]; then
  echo "Unknown step $step" >&2
  exit 2
fi
OMP_NUM_THREADS=4 python -u -m src.features.jittered --runtime "$runtime" --lvsm-checkpoint "$lvsm" --output "$run" --variants "$variants" \
  --candidate-cap "$candidate" --context-cap "$context" --workers "${WORKERS:-4}" "${decode[@]}"
python -u experiments/gain_rules/train_jittered.py prepare --features "$run" --output "$run"
python -u experiments/gain_rules/train_jittered.py fit --output "$run"
if [[ "${TRAIN_VIN:-0}" == 1 ]]; then
  python -u -m baselines.vin_nbv.train --inputs "$run/vin-inputs.pt" --variants "$run" --epochs "${VIN_EPOCHS:-200}" \
    --output "$run/models/vin_nbv"
fi
echo "Finished: $run/models"
