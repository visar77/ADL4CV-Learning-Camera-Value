# Reconstruction Gain Predictor

Rank possible camera views before acquiring their RGB images. The classifier maps frozen LVSM embeddings to six gain tiers with a single 32-unit hidden layer. Tier 0 is nonpositive PSNR change. Tiers 1–5 partition the positive gains observed on the training objects.

**These tiers belong to the command-line classifier only.** The current models and all baselines use fixed classes: 0 (redundant views only), 0–.25, .25–.5, .5–1, 1–2 and > 2 dB. Candidates with an average gain below 0 dB are dropped everywhere, and models of single test views ignore views below 0 dB. The rules are in [gain_rules.py](src/data/gain_rules.py), the results in [BASELINES.md](baselines/BASELINES.md). Do not compare them with results from before 2027-01-02 or from the command-line classifier.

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
| `src/models/backbones/` | Image encoders: LVSM, DA3 and DINOv3 (frozen), and a small CNN |
| `src/models/heads/` | Trainable architectures, among them the context-first head of `hl_reg_wide` |
| `src/features/`, `cluster/` | [Context features](docs/feature_extraction.md): from the frozen backbones to model inputs, and the jobs that extract them |
| `src/data/`, `src/utils/` | Shared samples, camera inputs, pose jitter, and utilities |
| [Baselines](baselines/BASELINES.md) | All baselines, their results, and the comparison with a new model |
| [Current models](experiments/gain_rules/README.md) | `hl_reg_wide` and `per_view` under the current label rules, each also with DA3 as its only backbone |
| [Cohort-split study](experiments/fastgs_ijkl_split/README.md) | `hl_reg_wide`, the best model without the evaluation cameras, and all models on the I/J and K/L split: [methods](experiments/fastgs_ijkl_split/METHODS.md) and [results](experiments/fastgs_ijkl_split/RESULTS.md) |
| [Gain on each test view](experiments/per_view_gain/README.md) | The best model when the evaluation cameras are known (`per_view` in the baselines): `hl_reg_wide` extended to predict the 14 single gains |
| [SSIM gain](experiments/ssim_gain/README.md) | The same models trained on SSIM instead of PSNR |
| [Redundant views](experiments/redundant_views/README.md) | Training with candidates that repeat a context view |
| [True RRI](experiments/rri_oracle/README.md) | How well the target of VIN-NBV ranks views for rendering quality |
| [Extra test sets](experiments/inference_sets/README.md) | The saved models on two further candidate sets |
| [Regression commands](experiments/regressor/README.md) | Archived training, evaluation, prediction, baselines, and manifest migration |
| [34-object ordinal study](experiments/cluster_34_ordinal/SUMMARY.md) | Matched classifier and regressor results, including prior checkpoint formats |

The numbers in different guides are not comparable with each other. The baselines use 1,400 objects, 14 test views and fixed cohorts for validation and test. `fastgs_ijkl_split` uses the same cohorts and labels, partly with an earlier version of the data, as its results state. `per_view_gain`, `ssim_gain`,
`redundant_views` and `rri_oracle` use the data of the baselines. `inference_sets` has its own candidates. The 34-object studies and the other `fastgs_*` experiments use earlier data with eight test views and their own object splits.

New backbones and complete architectures go to `src/models/`. `experiments/` holds what answers one question: data variants, class boundaries, checks, and small changes of a method. Methods that others are compared with go to `baselines/`.

Manifests and checkpoints use relative artifact paths. Keep the same relative layout when moving a run, or supply the dataset, views, and feature paths to `evaluate.py`.

Generated results are not tracked. Each experiment guide lists the commands that recreate them, and its `results/` links work once those commands have run.
