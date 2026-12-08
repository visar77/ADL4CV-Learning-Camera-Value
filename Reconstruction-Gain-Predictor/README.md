# Reconstruction Gain Predictor

Rank possible camera views before acquiring their RGB images. The classifier predicts six gain tiers. Tier 0 is nonpositive PSNR change; tiers 1–5 partition the positive gains observed on the training objects.

## DINOv2 experiment

Run these commands from this directory after `pip install -r requirements.txt`. They use the current workspace's manifest; replace the paths for another dataset.

```bash
DATASET=data/fastgs/all-with-cd.jsonl
FEATURES=data/fastgs/dinov2/features.pt

python dinov2_features.py --dataset "$DATASET" --output "$FEATURES" \
  --batch-size 16 --device cuda

python train.py --model dinov2 --pose-encoding none --dataset "$DATASET" \
  --features "$FEATURES" --seed 77 --batch-size 128 --output checkpoints/dinov2-none.pt
python train.py --model dinov2 --pose-encoding ape --dataset "$DATASET" \
  --features "$FEATURES" --seed 77 --batch-size 128 --output checkpoints/dinov2-ape.pt
python train.py --model dinov2 --pose-encoding relative --dataset "$DATASET" \
  --features "$FEATURES" --seed 77 --batch-size 128 --output checkpoints/dinov2-relative.pt
python train.py --model dinov2 --pose-encoding prope --dataset "$DATASET" \
  --features "$FEATURES" --seed 77 --batch-size 128 --output checkpoints/dinov2-prope.pt

python evaluate.py --checkpoint checkpoints/dinov2-none.pt --output checkpoints/dinov2-none.test.json
python evaluate.py --checkpoint checkpoints/dinov2-ape.pt --output checkpoints/dinov2-ape.test.json
python evaluate.py --checkpoint checkpoints/dinov2-relative.pt --output checkpoints/dinov2-relative.test.json
python evaluate.py --checkpoint checkpoints/dinov2-prope.pt --output checkpoints/dinov2-prope.test.json
```

The frozen backbone produces one global embedding per base image. `none` receives the candidate pose, `ape` additionally encodes the absolute base-view poses, `relative` pairs each embedding with the base pose relative to the candidate, and `prope` uses camera-aware attention. The same seed gives the runs the same object splits and gain tiers. Compare their accuracy, RPS, within-context Spearman, and selection regret on the saved test split. The extraction command resumes the compatible existing image cache. Use `--device cpu` if CUDA is unavailable. See [training and evaluation](docs/training.md) for the architecture and [feature caching](docs/feature_cache.md) for weights and preprocessing.

To compare PRoPE with patch features, create a separate patch cache and run:

```bash
python dinov2_features.py --dataset data/fastgs/all-with-cd.jsonl \
  --feature-type patches --output data/fastgs/dinov2-patches --batch-size 16 --device cuda

python train.py --model dinov2 --pose-encoding prope-patches \
  --dataset data/fastgs/all-with-cd.jsonl --features data/fastgs/dinov2-patches \
  --seed 77 --batch-size 128 --label-smoothing 0.1 \
  --output checkpoints/dinov2-prope-patches-smooth01.pt

python evaluate.py --checkpoint checkpoints/dinov2-prope-patches-smooth01.pt \
  --output checkpoints/dinov2-prope-patches-smooth01.test.json
```

The patch cache stores 256 half-precision tokens per image and requires much more disk space than the global cache. Patch attention is processed in small chunks; the effective training batch is still 128.

## Train and evaluate

Run the commands from this directory in an environment with `pip install -r requirements.txt`. The workspace's 34-object export can reuse its LVSM cache and the source images in `../cluster_34/views`.

```bash
python train.py \
  --dataset data/cluster_34/complete-34-psnr.jsonl \
  --views-root ../cluster_34/views \
  --features data/cluster_34/lvsm/features.pt \
  --output checkpoints/lvsm.pt

python evaluate.py --checkpoint checkpoints/lvsm.pt
```

Use `--loss ordinal-bce` to train the same six logits with cumulative BCE. Use `--model pose-only` and omit `--features` to train the camera-pose control. [Training and evaluation](docs/training.md) covers object splits, calibration, TensorBoard, and metrics.

To prepare a new dataset, join reconstruction results and calibrated images with `dataset.py`, then run `lvsm_features.py` to cache embeddings. [Feature caching](docs/feature_cache.md) has both commands.

## Rank new candidates

```bash
python predict.py --checkpoint checkpoints/lvsm.pt --input path/to/request.json
```

Each candidate gets six probabilities, a most likely tier, an expected tier used for ranking, and a signed expected gain in dB. The Python API is `from src import GainEstimator`. [Prediction inputs and outputs](docs/prediction.md) describes the JSON request and Python methods.

## Source and experiment guides

| Where | What it contains |
| --- | --- |
| `dataset.py`, `dinov2_features.py`, and `lvsm_features.py` | Manifest construction and frozen feature extraction |
| `train.py`, `evaluate.py`, `predict.py` | Classifier fitting, held-out evaluation, and direct prediction |
| `src/data/`, `src/models/`, `src/utils/` | Shared samples, networks, and utilities |
| [Regression commands](experiments/regressor/README.md) | Archived training, evaluation, prediction, baselines, and manifest migration |
| [34-object ordinal study](experiments/cluster_34_ordinal/SUMMARY.md) | Matched classifier and regressor results, including prior checkpoint formats |

Manifests and checkpoints use relative artifact paths. Keep the same relative layout when moving a run, or supply the dataset, views, and feature paths to `evaluate.py`.

Run the CPU test suite with `python -m unittest discover -s tests -v`. The independent LVSM verifier `python -m tests.verify_lvsm --checkpoint path/to/weights.pt` requires pretrained weights.
