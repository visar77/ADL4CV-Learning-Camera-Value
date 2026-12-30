# Reconstruction Gain Predictor

Rank possible camera views before acquiring their RGB images. The classifier maps frozen LVSM embeddings to six gain tiers with a single 32-unit hidden layer. Tier 0 is nonpositive PSNR change. Tiers 1–5 partition the positive gains observed on the training objects.

## Train and evaluate

Run the commands from this directory in an environment with `pip install -r requirements.txt`. Only the RRI labels of the [baselines](baselines/BASELINES.md) need `scipy`. The example uses the 34-object export, with its LVSM cache and source images in `data/cluster_34/`. Datasets are not in Git.

```bash
python train.py \
  --dataset data/cluster_34/complete-34-psnr.jsonl \
  --views-root data/cluster_34/views \
  --features data/cluster_34/lvsm/features.pt \
  --output checkpoints/lvsm.pt

python evaluate.py --checkpoint checkpoints/lvsm.pt
```

Use `bash train.sh` for the combined FastGS dataset with train-only Fibonacci pose jitter. The launcher uses CUDA for the frozen LVSM forward passes and saves a resume state after each epoch. [Launcher settings and resume instructions](docs/training.md#jittered-fastgs-launcher)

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
| `dataset.py` and `lvsm_features.py` | Manifest construction, LVSM feature extraction, and cache access |
| `train.py`, `evaluate.py`, `predict.py` | Classifier fitting, held-out evaluation, and direct prediction |
| `src/data/`, `src/models/`, `src/utils/` | Shared samples, networks, and utilities |
| [Context features](da3_geometry/README.md) | Frozen DA3, DINOv3 and LVSM features of the context views, and the cluster job that extracts them |
| [Baselines](baselines/BASELINES.md) | All baselines, their results, and the comparison with a new model |
| [Regression commands](experiments/regressor/README.md) | Archived training, evaluation, prediction, baselines, and manifest migration |
| [34-object ordinal study](experiments/cluster_34_ordinal/SUMMARY.md) | Matched classifier and regressor results, including prior checkpoint formats |

The numbers in different guides are not comparable with each other. The baselines use 1,400 objects, 14 test views and fixed cohorts for validation and test. The 34-object studies and the `fastgs_*` experiments use earlier data with eight test views and their own object splits.

Manifests and checkpoints use relative artifact paths. Keep the same relative layout when moving a run, or supply the dataset, views, and feature paths to `evaluate.py`.

Generated results are not tracked. Each experiment guide lists the commands that recreate them, and its `results/` links work once those commands have run.
