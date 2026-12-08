# Classifier training and evaluation

`train.py` fits `lvsm` (default), `pose-only`, or `dinov2`. Image-backbone training reads a feature cache and fits only the classifier head. The pose control learns from the relative camera poses, using the same tier labels. Select `--loss softmax-ce` (default) or `--loss ordinal-bce`. Both losses train six logits and use softmax at inference. Ordinal BCE supervises the cumulative probability of exceeding each tier boundary.

Use `--label-smoothing 0.1` to mix 10% of the uniform distribution over the six tiers into the true-tier target. The allowed range is 0 through 1, with 0 as the default. Ordinal BCE computes its cumulative targets from the same smoothed distribution. The selected smoothing applies to training and validation loss. Held-out metrics use the original tiers.

Each row represents a context and a candidate view. Training filters renderer redundancy controls, averages repeated physical actions, and uses the measured signed PSNR difference as the label. It fits the five positive tiers and tier means on the training objects. Gains at or below zero belong to tier 0. The training split needs enough distinct positive gains to establish all five positive tiers.

## DINOv2 and pose encoding

Run the DINOv2 commands in the [README](../README.md#dinov2-experiment) with `--pose-encoding none`, `ape`, `relative`, `prope`, or `prope-patches`. All use frozen, 768-dimensional DINOv2 features. In the first three variants, a shared MLP processes each global image embedding, then a masked mean pools the views. The pooled vector and log view count feed the final six-class MLP; `none` and `ape` also pass the candidate pose to that MLP. Feature normalization is fitted only on training-object views and saved in the head.

With `none`, the base camera poses are not inputs; the candidate pose is supplied directly. With `ape`, each base embedding is concatenated with the encoding of its own pose **before** the shared view MLP, and the candidate pose is encoded too. A pose is its camera-to-world translation and first two rotation columns (nine numbers), converted to OpenCV camera convention. APE retains those numbers and adds sine and cosine at four frequencies, `pi * 2^k` for `k = 0..3`. It encodes absolute values in the manifest's world coordinate frame, so use consistent coordinate systems and units across objects. The view aggregation is insensitive to view ordering and masks padded views. DINOv2's own image-patch positional embeddings are present in all variants; the optional APE is for camera poses.

With `relative`, each base camera is expressed in the candidate camera's coordinates. The three relative translation components are divided by the RMS spread of the base camera centers and transformed with `asinh`; a unit scale is used when the spread is at most `1e-6`. The first two columns of the relative rotation supply six more components. The same four sinusoidal frequencies encode these nine values into 81 features, including the original values. Each encoding is concatenated with its corresponding DINOv2 embedding before the shared view MLP. The validity mask remains separate and padded views are excluded from pooling. No absolute candidate pose is added after pooling.

With `prope`, a learned candidate query attends to the context embeddings. Following [PRoPE](https://arxiv.org/abs/2507.10496), camera projection matrices transform the query, keys, values, and attention output. This variant needs calibrated intrinsics for all context and candidate cameras; it does not need candidate RGB. Intrinsics are normalized by image size and centered, while camera-to-world poses are converted to OpenCV. Unlike `relative`, camera translations retain the manifest's units, so use consistent scales across objects. The existing global DINOv2 cache is reused. Because each view contributes one global token, the original 2D patch-position component is the identity; this is not patch-level PRoPE. Padded views are masked, and the attention result and log view count feed the six-class head.

With `prope-patches`, each context image contributes its 16×16 DINOv2 patch tokens instead. One learned query is shared across a 16×16 candidate grid; these queries contain no candidate RGB. PRoPE applies the camera projection and 2D rotary patch positions to queries, keys, values, and outputs, then averages the candidate-grid outputs before six-class prediction. The classifier's trainable width is the same as for global PRoPE. It requires the separate patch cache and calibrated intrinsics. Feature normalization uses training-view patches only.

All variants use context RGB images and camera poses; `prope` and `prope-patches` additionally use camera intrinsics. None uses candidate images or fine-tunes DINOv2. To make the ablation meaningful, keep the dataset, split or seed, loss, batch size, and other settings identical. The relative and PRoPE models use the candidate before pooling, unlike `ape`, and PRoPE changes the aggregation to attention, so these comparisons also change the fusion architecture.

## Object splits

The default is a seeded 80/10/10 whole-object split, rounded with at least one validation and one test object. Use `--seed` to set the seed. To reuse a particular fold, pass `--split-file` with JSON lists named `train`, `validation`, and `test`. Assign each manifest object once. Archived whole-object folds identify actions through their study's action index, whose scene IDs can supply the corresponding object lists.

The optimizer is AdamW with learning rate 0.003 and weight decay 0.1. It uses the full training split by default. Pass `--batch-size 64` or `--batch-size 128` to shuffle the training actions each epoch using the run seed and take one optimizer step per batch, including the final partial batch. An epoch still covers the full training split. The epoch's training loss is averaged over samples.

Patch-level PRoPE divides each optimizer batch into microbatches of at most four, accumulates sample-weighted gradients, and takes the same one optimizer step per requested batch. Validation and test scoring are also chunked without changing their sample weighting. The optimizer, scheduler, and checkpoint-selection rules are unchanged; chunking can change random dropout draws and floating-point rounding.

The classifier sets dropout in `src/models/classifier.py`. Each epoch evaluates the selected training loss on the full validation split. The validation loss drives learning-rate reduction on a plateau, selection of the best checkpoint, and early stopping with the `PATIENCE` set in `train.py`. Use `--epochs` to override the `MAX_EPOCHS` default.

Training prints a JSON `run_config` before the first epoch. It includes the effective architecture and dropout, optimizer and scheduler settings, early stopping, loss and smoothing, seed, epoch budget, effective batch size, optimizer steps per epoch, device, inputs, and exact object splits. Pipe training output through `tee train.log` to keep this record with the epoch logs. The checkpoint also stores the hyperparameters. Epoch logs show `val_loss`, and the final summary reports the best `validation_loss` and total optimizer steps.

## TensorBoard

Each training invocation creates a separate run under `tensorboard/` beside its output checkpoint. The `run_config` prints the exact path under `paths.tensorboard`. To see runs started with `train.sh`, launch TensorBoard from the predictor directory and open `http://localhost:6006`.

```bash
tensorboard --logdir runs
```

For `--output checkpoints/lvsm.pt`, use `tensorboard --logdir checkpoints/tensorboard`. The Scalars tab shows `loss/train` and `loss/validation` per epoch. `scheduler/learning_rate` starts with the initial rate at step 0, then records the rate after each epoch's scheduler update. A drop at epoch *N* takes effect for training in epoch *N* + 1.

## Evaluate the saved test split

```bash
python evaluate.py --checkpoint checkpoints/lvsm.pt --output checkpoints/lvsm.test.json
```

The checkpoint carries calibration, training-only embedding normalization, exact split IDs, and artifact references. Evaluation detects changed observations and uses the saved feature-cache configuration. It reports modal tier accuracy, top-3 tier accuracy, within-one tier accuracy, RPS, within-context Spearman, and single-camera selection regret in dB. `top3_accuracy` checks whether the true tier is among the three highest-probability tiers, with ties ordered by increasing tier index. `within_one` checks whether the most probable tier is at most one tier from the true tier. The ranking metrics use expected tier and average across objects. Set `--dataset`, `--views-root`, or `--features` to point to relocated inputs.

Use the [regression archive](../experiments/regressor/README.md) for regression-format checkpoints and the [ordinal study](../experiments/cluster_34_ordinal/SUMMARY.md) for saved research runs.
