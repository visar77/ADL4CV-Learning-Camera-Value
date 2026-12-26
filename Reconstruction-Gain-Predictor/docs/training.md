# Classifier training and evaluation

`train.py` fits either `lvsm` (default) or `pose-only`. LVSM training fits the classifier head over frozen features. The pose control learns from the relative camera poses, using the same tier labels. Select `--loss softmax-ce` (default) or `--loss ordinal-bce`. Both losses train one logit per tier and use softmax at inference. Ordinal BCE supervises the cumulative probability of exceeding each tier boundary.

Use `--label-smoothing 0.1` to mix 10% of the uniform distribution over the tiers into the true-tier target. The allowed range is 0 through 1, with 0 as the default. Ordinal BCE computes its cumulative targets from the same smoothed distribution. The default validation loss uses the same smoothing. Held-out metrics use the original tiers.

Each row represents a context and a candidate view. Training filters renderer redundancy controls, averages repeated physical actions, and uses the measured signed PSNR difference as the label. It fits the tier means, and the limits of the default `dynamic` tiers, across the training objects.

## Gain tiers

The environment variable `GAIN_TIERS` chooses the tiers for all scripts:

| Tier | `dynamic` (default) | `fixed` |
| --- | --- | --- |
| 0 | at or below 0 dB | below 0.25 dB, including losses |
| 1 | smallest fifth of the positive training gains | 0.25 to 0.5 dB |
| 2 | second fifth | 0.5 to 1 dB |
| 3 | third fifth | 1 to 2 dB |
| 4 | fourth fifth | at least 2 dB |
| 5 | largest fifth | |

Dynamic limits change with the training objects. Fixed limits stay the same across datasets. A gain exactly on a limit belongs to the higher tier, except that 0 dB is always tier 0. Evaluate and predict with the same setting that trained the checkpoint. Accuracies from the two settings aren't comparable.

## Object splits

The default is a seeded 80/10/10 whole-object split, rounded with at least one validation and one test object. Use `--seed` to set the seed. To reuse a particular fold, pass `--split-file` with JSON lists named `train`, `validation`, and `test`. Assign each manifest object once. Archived whole-object folds identify actions through their study's action index, whose scene IDs can supply the corresponding object lists.

The optimizer is AdamW with learning rate 0.003 and weight decay 0.1. It uses the full training split by default. Pass `--batch-size 64` or `--batch-size 128` to shuffle the training actions each epoch using the run seed and take one optimizer step per batch, including the final partial batch. An epoch still covers the full training split. The epoch's training loss is averaged over samples.

Set `--dropout` to override the classifier's default. Each epoch evaluates the full validation split. The selected validation metric drives learning-rate reduction on a plateau, selection of the best checkpoint, and early stopping. Use `--validation-metric rps` to select by ranked probability score. The default uses the configured training loss. Use `--epochs` to override the CLI's default budget.

Training prints a JSON `run_config` before the first epoch. It includes the effective architecture and dropout, optimizer and scheduler settings, early stopping, loss and smoothing, seed, epoch budget, effective batch size, optimizer steps per epoch, device, inputs, and exact object splits. Pipe training output through `tee train.log` to keep this record with the epoch logs. The checkpoint also stores the hyperparameters. Epoch logs show `val_loss`, and the final summary reports the best `validation_loss` and total optimizer steps.

## Jittered FastGS launcher

`bash train.sh` uses the combined FastGS corpus, a 32-unit LVSM head,
softmax CE, smoothing 0.10, dropout 0.20, batch size 128, seed 77,
100 epochs, and validation RPS. The global positive-tier cutoffs and
embedding normalization come from the clean training data.

Each epoch moves every training lattice index by a single shared angle
and direction, reused for that camera in every context and candidate
slot. The cap is 1.5° or 30% of its nearest-neighbor separation, whichever
is smaller. The original RGB is paired with the jittered pose. The
launcher recomputes the frozen LVSM embeddings for the training partition
and uses the original cache for validation and test.

CUDA is the default for LVSM extraction. The head fits on CPU. The
launcher looks for the exact weights named by the cache, then the
predictor's local weights. Supply `LVSM_CHECKPOINT` if the matching file
is stored elsewhere. The checkpoint hash, input size, latent count, and
precision follow the clean cache. `TRAIN_DATA_DIR` can override
`data/fastgs-all`, and `PREDICTOR_PYTHON` can select an interpreter.

```bash
LVSM_CHECKPOINT=/path/to/lvsm_scene_encoder_decoder_res512.pt bash train.sh
```

An augmented epoch includes a full LVSM pass over the training actions.
The earlier clean-feature extraction over the combined corpus took about
30 minutes on the cluster. That timing gives a rough scale for the
encoder cost, with actual jittered epoch times logged during the run.
The launcher saves `model.resume.pt` after each completed epoch, including
optimizer, scheduler, and RNG state. To continue, set `TRAIN_RUN_DIR` to
that run's directory and keep the same dataset and settings. The
interrupted epoch starts from the beginning with the same jitter draw.
The best checkpoint and clean held-out evaluation are saved as
`model.pt` and `test.json` when training completes.

```bash
TRAIN_RUN_DIR=runs/fastgs-all-ce-jitter-YYYYMMDD-HHMMSS \
  LVSM_CHECKPOINT=/path/to/lvsm_scene_encoder_decoder_res512.pt bash train.sh
```

For a small CPU smoke run, set `LVSM_DEVICE=cpu` and `TRAIN_EPOCHS` to a
short budget, and point `TRAIN_DATA_DIR` to a matching reduced cache and
manifest. For GPU memory control, `JITTER_CANDIDATE_BATCH_SIZE` defaults to 1.

## Perceiver on image features

`train_other_models.py` trains the Perceiver head on patch features of a frozen image backbone, by default DINOv2 ViT-S/14.

```bash
GAIN_TIERS=fixed python train_other_models.py \
  --dataset data/fastgs-a-to-l/all-14view.jsonl \
  --split-file data/fastgs-a-to-l/split.json \
  --output runs/my-perceiver-dinov2
```

`GAIN_TIERS` chooses the [gain tiers](#gain-tiers). The model predicts a distribution over 32 gain bins. Its loss, in `src/models/losses.py`, adds HL-Gauss on the gain, a soft tier loss, and a ListNet ranking of the candidates in each view set. Every view set therefore needs the same number of candidates.

The backbone runs once per image. Its features are saved beside the dataset, or in `--features`, and later runs reuse them. The cache is found by image path, so choose a new folder if the images change.

Training stops after `--patience` epochs without a better validation loss, then tests the best epoch. The output folder holds `model.pt`, `result.json` with settings and scores, and `test_output.pt`. `evaluate.py` and `predict.py` can't read this checkpoint.

## TensorBoard

Each training invocation creates a separate run under `tensorboard/` beside its output checkpoint. The `run_config` prints the exact path under `paths.tensorboard`. To see runs started with `train.sh`, launch TensorBoard from the predictor directory and open `http://localhost:6006`.

```bash
tensorboard --logdir runs
```

For `--output checkpoints/lvsm.pt`, use `tensorboard --logdir checkpoints/tensorboard`. The Scalars tab shows `loss/train` and `loss/validation` per epoch. In RPS runs, the validation series contains RPS. `scheduler/learning_rate` records the starting rate and each scheduler update. A drop at epoch *N* takes effect for training in epoch *N* + 1. Jittered runs also log the angular offsets, minimum lattice-resolution gap, and embedding extraction time under `jitter/`.

## Evaluate the saved test split

```bash
python evaluate.py --checkpoint checkpoints/lvsm.pt --output checkpoints/lvsm.test.json
```

The checkpoint carries calibration, training-only embedding normalization, exact split IDs, and artifact references. Evaluation detects changed observations and uses the saved LVSM cache configuration. It reports modal tier accuracy, top-3 tier accuracy, within-one tier accuracy, RPS, within-context Spearman, and single-camera selection regret in dB. `top3_accuracy` checks whether the true tier is among the three highest-probability tiers, with ties ordered by increasing tier index. `within_one` checks whether the most probable tier is at most one tier from the true tier. The ranking metrics use expected tier and average across objects. Set `--dataset`, `--views-root`, or `--features` to point to relocated inputs.

Use the [regression archive](../experiments/regressor/README.md) for regression-format checkpoints and the [ordinal study](../experiments/cluster_34_ordinal/SUMMARY.md) for saved research runs.
