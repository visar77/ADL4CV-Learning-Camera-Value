# Reproduce the fixed gain-tier experiments

Use the [FastGS-all inputs and environment](../fastgs_six_class_head_capacity/README.md).
Run the commands below from `Reconstruction-Gain-Predictor/`. Each head
uses the same object split, frozen LVSM features, seeds 77–79, and
validation ranked probability score. Gain means candidate-minus-base
PSNR in dB. A gain exactly at a cutoff belongs to the lower tier.
Run the full sequence in a clean checkout with the local data available.
Later commands read earlier runs from their default output directories.

| Tier | Five classes | Six classes |
| --- | --- | --- |
| 0 | ≤0 | ≤0 |
| 1 | (0, 0.5] | (0, 0.5] |
| 2 | (0.5, 1] | (0.5, 1] |
| 3 | (1, 1.5] | (1, 1.5] |
| 4 | >1.5 | (1.5, 2] |
| 5 | — | >2 |

## Fixed boundaries and loss variants

```bash
python -m experiments.fastgs_fixed_gain_tiers.run --classes 5
python -m experiments.fastgs_fixed_gain_tiers.run --classes 6
python -m experiments.fastgs_fixed_gain_tiers.run --classes 6 --inverse-frequency
python -m experiments.fastgs_fixed_gain_tiers.run --classes 6 --sqrt-inverse-frequency
python -m experiments.fastgs_fixed_gain_tiers.run --classes 6 --focal
python -m experiments.fastgs_fixed_gain_tiers.tune_losses
python -m experiments.fastgs_fixed_gain_tiers.run --classes 6 --focal 10
```

The loss sweep compares 2×, 4×, and 8× penalties on the two easiest
validation tiers, and focal gamma 2, 3, and 5 with a lower-smoothing
trial at gamma 3. It selects settings on validation before test scoring.
The ordinary weighted losses normalize action weights to mean one.
Multiclass focal multiplies each label-smoothed loss by the true-class
probability's focal factor.

## Tune weights to reduce tier error gaps

Run the following in order. The first search updates relative class
weights from the validation error gaps, then refines the highest-ranked
settings. The later searches tune the weights across three development-only
object folds and refit the selected weights on the original split. The
second cross-validation search gives top-1 75% of each weight update.

```bash
python -m experiments.fastgs_fixed_gain_tiers.balance_tier_errors
python -m experiments.fastgs_fixed_gain_tiers.balance_tier_errors \
  --refine-from experiments/fastgs_fixed_gain_tiers/results/6-classes-balanced-errors \
  --output experiments/fastgs_fixed_gain_tiers/results/6-classes-balanced-errors-refined
python -m experiments.fastgs_fixed_gain_tiers.balance_tier_errors_cv
python -m experiments.fastgs_fixed_gain_tiers.balance_tier_errors_cv \
  --start experiments/fastgs_fixed_gain_tiers/results/6-classes-balanced-errors-cv \
  --output experiments/fastgs_fixed_gain_tiers/results/6-classes-balanced-errors-top1 \
  --top1-emphasis .75 --step 1 --rounds 2
python -m experiments.fastgs_fixed_gain_tiers.alpha_focal
```

The last command fixes focal gamma at 5 and compares powers 0.25 and
0.50 of the previously selected class weights on the same development
folds. The selection minimizes the larger of the two per-tier error
gaps, with higher worst-tier accuracy as a tie-break.

## Plots and paired comparisons

Every experiment with test scores writes its protocol, checkpoints,
per-tier score CSV, and PNG/SVG plots under `results/`. Plots show the
training loss, label smoothing, focal gamma or the effective class weights,
and 95% object-bootstrap intervals. Weights follow the plotted tier order.
Use `--fit-only` then `--plot-only` if PyTorch and Matplotlib are in separate
environments. For code changes or repeat fits, choose a fresh output folder.

The comparison utility replays both local sets of checkpoints and
resamples whole test objects for paired intervals. The default compares
ordinary CE and inverse-frequency CE. Use `--reference` and `--candidate`
for a specific pair of runs.

```bash
python -m experiments.fastgs_fixed_gain_tiers.compare_weighted \
  --reference experiments/fastgs_fixed_gain_tiers/results/6-classes-loss-tuning/focal-gamma5 \
  --candidate experiments/fastgs_fixed_gain_tiers/results/6-classes-focal-gamma10
```

Point `--candidate` to the `selected/` directory for a run chosen by a
validation sweep. The utility writes the paired CSV to the candidate directory.
