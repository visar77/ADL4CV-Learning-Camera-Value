# Training size and head width for 11-class gain prediction

The linked files under `results/` are generated and not tracked. The commands below recreate them.

Adding training objects improved held-out-object accuracy and camera ranking
for both losses at both widths. Most of the improvement came by 14 objects.
Widening the head from 32 to 128 units increased trainable parameter count
from 26,550 to 104,598. At the largest training budget, the paired intervals
for the effect of widening included zero for both metrics under both losses.

## Results

Each cell reports **exact class accuracy / within-context Spearman ρ**.

| Loss and hidden width | 4 objects | 9 objects | 14 objects | 20–21 objects |
| --- | ---: | ---: | ---: | ---: |
| Softmax CE, 32 | 22.65% / 0.301 | 25.17% / 0.386 | 27.07% / 0.438 | 27.88% / 0.451 |
| Ordinal BCE, 32 | 21.23% / 0.302 | 24.73% / 0.395 | 26.56% / 0.444 | 27.21% / 0.456 |
| Softmax CE, 128 | 22.64% / 0.303 | 24.82% / 0.383 | 26.98% / 0.438 | 27.71% / 0.453 |
| Ordinal BCE, 128 | 21.79% / 0.286 | 24.97% / 0.386 | 26.66% / 0.443 | 27.85% / 0.447 |

Across the four variants, moving from 4 to 20–21 training objects improved
accuracy by 5.07–6.06 percentage points and Spearman by 0.150–0.160.
Every paired interval excluded zero over that step. The final step from
14 to 20–21 objects added 0.65–1.20 points of accuracy and 0.004–0.015 in
Spearman. At 128 units, its paired interval excluded zero for softmax
Spearman (+0.015 [0.003, 0.028]) and narrowly excluded zero for ordinal
BCE accuracy (+1.20 percentage points [0.02, 2.43]). The other six final-step
intervals included zero.

At 20–21 objects, the width increase changed softmax accuracy by −0.18
percentage points [−1.21, 0.88] and Spearman by +0.002 [−0.012, 0.017].
For ordinal BCE it changed accuracy by +0.65 points [−0.76, 2.03] and
Spearman by −0.010 [−0.022, 0.003]. The 32-unit head achieved the highest
point estimate for each metric, with softmax for exact accuracy and ordinal
BCE for Spearman. Within each width, the intervals for the loss difference
also crossed zero for both metrics at the full budget.

[Learning curves figure](results/learning_curves.pdf) ·
[All metrics](results/learning_curves.csv) ·
[Paired differences](results/paired_changes.csv) ·
[Per-object metrics](results/per_object.csv)

## Method

This study varies the number of training objects, the classifier width, and
the training loss. It uses frozen LVSM features and one pose-aware architecture
with a shared pose encoder, pooled camera features, a pose skip connection,
and a one-hidden-layer GELU correction. Both losses use the same 11 output
logits, softmax probabilities, initial weights at a given width and
hyperparameter setting, and training-subset class priors. Width changes
from 32 to 128 in the correction layer. The pose encoder stays at 16 units.

Softmax CE scores the probability of the observed class. Ordinal BCE scores
all ten boundary events. For each cutoff it takes the sum of the softmax
probabilities above that cutoff and compares it with the observed binary
outcome. The implementation computes those odds directly in log space.
This experiment's ordinal BCE therefore uses a different parameterization
from the earlier single-score head with learned ordered thresholds.

Tier 0 denotes gain at or below 0 dB. Ten positive tiers are calibrated
from each outer fold's full training pool in the original study, and all
training sizes use those same cutoffs. Each smaller head trains on 4, 9,
or 14 objects across three nested draws per fold. The full fit uses 20–21
objects. This measures the effect of head-training data with a fixed
training-calibrated target scale. Normalization and the starting class
priors use the actual fitting subset. Validation and test objects are
held out from both head fitting and tier calibration. Validation ranked
probability score selects the hyperparameters and checkpoints from the
same three learning-rate, dropout and weight-decay combinations in every
cell. Within each width and fold, both losses use the same initialization
seed and the same schedule and stopping rules.

Accuracy uses the most probable tier. Spearman ranks candidates by their
expected tier within each of 340 contexts and gives each of the 34 test
objects equal weight. All 3,400 actions are covered once per training draw
through the five held-out folds. We average the three draws at smaller
budgets before calculating paired differences. The 95% paired intervals
resample the same 34 objects 10,000 times with the fitted folds held fixed.

The run completed 200 fits selected from 600 optimization trials.
Aggregation checked all 136,000 held-out probability vectors against the
archived test membership and training-only calibration. All 20 full-budget
checkpoints replayed their 13,600 probability vectors exactly. Five ordinal
tests passed. The predictor suite had 39 passes and one CUDA skip.
[Analysis audit](results/analysis_audit.json) · [Checkpoint audit](results/checkpoint_audit.json)

## Reproduction

From the predictor directory in its PyTorch environment:

```bash
export PYTHONPATH=.:experiments/cluster_34_ordinal:experiments/cluster_34_heads:experiments/cached_gain_generalization
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
experiment=experiments/cluster_34_ordinal/width_learning_curves
python "$experiment/run_study.py"
python "$experiment/analyze_study.py"
python "$experiment/plot_curves.py"
```

Training accepts an existing input fixture with `--verified-inputs`.
Omitting this flag rebuilds the fixture using the source results and
frozen LVSM cache. The input fixture can also be saved separately with
`python experiments/cluster_34_heads/inputs.py --output <fixture-directory>`
and passed to `verify_checkpoints.py --verified-inputs` for replay.
`--resume` reuses completed folds with matching data, settings, and splits.
