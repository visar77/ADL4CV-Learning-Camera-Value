# Classifier training and evaluation

`train.py` fits either `lvsm` (default) or `pose-only`. LVSM training reads a feature cache and fits only the 32-unit classifier. The pose control learns from the relative camera poses, using the same tier labels. Select `--loss softmax-ce` (default) or `--loss ordinal-bce`. Both losses train 11 logits and use softmax at inference. Ordinal BCE supervises the cumulative probability of exceeding each tier boundary.

Each row represents a context and a candidate view. Training filters renderer redundancy controls, averages repeated physical actions, and uses the measured signed PSNR difference as the label. It fits the ten positive tiers and tier means on the training objects. Gains at or below zero belong to tier 0. The training split needs enough distinct positive gains to establish all ten positive tiers.

## Object splits

The default is a seeded 80/10/10 whole-object split, rounded with at least one validation and one test object. Use `--seed` to set the seed. To reuse a particular fold, pass `--split-file` with JSON lists named `train`, `validation`, and `test`. Assign each manifest object once. Archived whole-object folds identify actions through their study's action index, whose scene IDs can supply the corresponding object lists.

The optimizer is full-batch AdamW with learning rate 0.003 and weight decay 0.1. The hidden layer uses dropout 0.2. Training monitors full-validation ranked probability score (RPS), reduces the learning rate on a plateau, and stops after 20 epochs without improvement. The default budget is 140 epochs, with `--epochs` available for short runs.

## Evaluate the saved test split

```bash
python evaluate.py --checkpoint checkpoints/lvsm.pt --output checkpoints/lvsm.test.json
```

The checkpoint carries calibration, training-only embedding normalization, exact split IDs, and artifact references. Evaluation detects changed observations and uses the saved LVSM cache configuration. It reports modal tier accuracy, within-one tier accuracy, RPS, within-context Spearman, and single-camera selection regret in dB. The ranking metrics use expected tier and average across objects. Set `--dataset`, `--views-root`, or `--features` to point to relocated inputs.

Use the [regression archive](../experiments/regressor/README.md) for regression-format checkpoints and the [ordinal study](../experiments/cluster_34_ordinal/SUMMARY.md) for saved research runs.
