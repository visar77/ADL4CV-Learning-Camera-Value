# Reconstruction Gain Predictor

Rank possible camera views before acquiring their RGB images. The classifier maps frozen LVSM embeddings to gain tiers with a single 32-unit hidden layer. By default there are six: tier 0 is nonpositive PSNR change, and tiers 1–5 partition the positive gains observed on the training objects. `GAIN_TIERS=fixed` uses [fixed limits](docs/training.md#gain-tiers) instead. A second model reads frozen DINOv2 patch features with a [Perceiver head](#train-the-perceiver-on-dinov2-features).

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

Use `bash train.sh` for the combined FastGS dataset with train-only Fibonacci pose jitter. The launcher uses CUDA for the frozen LVSM forward passes and saves a resume state after each epoch. [Launcher settings and resume instructions](docs/training.md#jittered-fastgs-launcher)

Use `--loss ordinal-bce` to train the same logits with cumulative BCE. Use `--model pose-only` and omit `--features` to train the camera-pose control. [Training and evaluation](docs/training.md) covers object splits, calibration, TensorBoard, and metrics.

To prepare a new dataset, join reconstruction results and calibrated images with `dataset.py`, then run `lvsm_features.py` to cache embeddings. [Feature caching](docs/feature_cache.md) has both commands.

## Train the Perceiver on DINOv2 features

```bash
GAIN_TIERS=fixed python train_other_models.py \
  --dataset data/fastgs-a-to-l/all-14view-redundant.jsonl \
  --split-file data/fastgs-a-to-l/split.json \
  --output runs/my-perceiver-dinov2
```

This trains the Perceiver head, stops early, and tests the best epoch. `runs/my-perceiver-dinov2/result.json` holds the scores. DINOv2 stays frozen. Its weights are downloaded on first use, and its features are cached beside the dataset for later runs.

`GAIN_TIERS=fixed` selects six tiers with fixed limits: at most 0 dB (which includes redundant candidates), up to 0.25, 0.25–0.5, 0.5–1, 1–2, and at least 2 dB. The default, `dynamic`, uses the six tiers above, with limits from the training objects. Use `--backbone` for another image backbone, such as `convnext_tiny`. `evaluate.py` and `predict.py` don't support these checkpoints yet. [Perceiver training](docs/training.md#perceiver-on-image-features) covers the loss, the feature cache, and the output files.

## Train Perceiver14, TwoShapeNet and BeliefNet

```bash
python train_perceiver14.py --model twoshapenet \
  --dataset data/fastgs-a-to-l/all-14view-redundant.jsonl \
  --split-file data/fastgs-a-to-l/split.json \
  --output runs/my-twoshapenet --test
```

These models predict the gain on each of the 14 test views, and rank the candidates by the mean. `perceiver14` sees the object through DINOv2 features and a visual hull, `perceiver14v2` through DINOv2 features and VGGT depth maps. `twoshapenet` also measures what is still unknown about the shape: the space that the outlines of the images allow but the depth maps rule out. `beliefnet`, the most accurate, computes what one more camera adds to the knowledge about every point of a completed shape. Its first training also trains the small 3D network that completes the shapes, and builds all its caches. They always use the six fixed tiers. [Perceiver14 training](docs/training.md#perceiver14-twoshapenet-and-beliefnet) covers the caches, the setup of the depth models, and the output files.

## Rank new candidates

```bash
python predict.py --checkpoint checkpoints/lvsm.pt --input path/to/request.json
```

Each candidate gets one probability per tier, a most likely tier, an expected tier used for ranking, and a signed expected gain in dB. The Python API is `from src import GainEstimator`. [Prediction inputs and outputs](docs/prediction.md) describes the JSON request and Python methods.

## Source and experiment guides

| Where | What it contains |
| --- | --- |
| `dataset.py` and `lvsm_features.py` | Manifest construction, LVSM feature extraction, and cache access |
| `train.py`, `evaluate.py`, `predict.py` | Classifier fitting, held-out evaluation, and direct prediction |
| `train_other_models.py` | Training and testing of the Perceiver head on image features |
| `train_perceiver14.py` | Training and testing of Perceiver14, Perceiver14V2, TwoShapeNet and BeliefNet |
| `src/data/`, `src/models/`, `src/utils/` | Shared samples, networks, and utilities |
| `src/models/backbone.py`, `src/models/perceiver.py` | Image backbones (ConvNeXt, ResNet, DINOv2, DINOv3) and the Perceiver head over their patch features |
| `src/models/losses.py`, `src/data/image_features.py` | The Perceiver's loss, and the cache and batches of its image features |
| `src/models/perceiver14.py`, `src/models/perceiver14v2.py` | The two networks, their loss, and the tiers from their gain distributions |
| `src/data/perceiver14.py`, `src/data/perceiver14v2.py` | Their inputs: tokens, cameras, visual hulls, and surfaces from depth maps |
| `src/data/surface_numbers.py`, `src/utils/surface.py`, `src/utils/visual_hull.py` | What each camera sees of the object, and what a candidate would add |
| `src/models/two_shape_net.py`, `src/data/two_shape_net.py`, `src/data/shape_numbers.py` | TwoShapeNet, its inputs, and the numbers on the unknown part of the shape |
| `src/models/belief_net.py`, `src/data/belief_net.py` | BeliefNet and its inputs |
| `src/data/completed_shapes.py`, `src/data/object_scale.py` | Caches of BeliefNet: completed shapes, and shape numbers at the scale of the object |
| `src/models/vggt.py`, `src/models/da3.py`, `src/data/depth_maps.py` | VGGT-1B, Depth Anything 3, and the cache of their depth maps |
| [Regression commands](experiments/regressor/README.md) | Archived training, evaluation, prediction, baselines, and manifest migration |
| [34-object ordinal study](experiments/cluster_34_ordinal/SUMMARY.md) | Matched classifier and regressor results, including prior checkpoint formats |

Manifests and checkpoints use relative artifact paths. Keep the same relative layout when moving a run, or supply the dataset, views, and feature paths to `evaluate.py`.

Run the CPU test suite with `python -m unittest discover -s tests -v`. The independent LVSM verifier `python -m tests.verify_lvsm --checkpoint path/to/weights.pt` requires pretrained weights.
