# Cross entropy versus ordinal BCE for camera gain prediction

The linked files under `results/` are generated and not tracked. The commands below recreate them.

**Softmax CE gave the highest class accuracy. Ordered CE generally gave the
best camera choices.** For the validation-selected LVSM models, ordered CE
reduced selection regret relative to ordinal BCE in all six split-and-scale
comparisons. It also reduced regret relative to softmax CE in five. The
difference was clearest on held-out candidate views and on ten-tier context
holdout.

## Matched held-out results

Each method selects its LVSM head on the same validation criterion.
Each cell shows **camera-selection regret in dB / exact class accuracy**.
Regret is the measured gain of the best available camera minus the gain of
the selected camera. The camera score is expected tier.

| Holdout | Positive tiers | Ordinal BCE | Ordered CE | Softmax CE |
| --- | ---: | ---: | ---: | ---: |
| Candidate views | 5 | 0.201 / 38.1% | **0.196** / 39.8% | 0.275 / **44.0%** |
| Candidate views | 10 | 0.203 / 20.3% | **0.189** / 23.8% | 0.260 / **25.0%** |
| Whole contexts | 5 | 0.374 / 40.8% | 0.356 / 42.8% | **0.352** / **48.3%** |
| Whole contexts | 10 | 0.341 / 24.0% | **0.323** / 25.6% | 0.386 / **29.4%** |
| Whole objects | 5 | 0.395 / 39.0% | **0.340** / 40.6% | 0.349 / **46.5%** |
| Whole objects | 10 | 0.372 / 22.6% | **0.342** / 24.0% | 0.351 / **27.8%** |

[All head and loss results](results/comparison.csv) ·
[Object-paired comparisons](results/paired_comparisons.csv)

### What changing the loss did

On candidate-view holdout, validation chose the same linear LVSM context +
candidate head in every fold for all methods. At ten tiers, switching from
ordinal BCE to ordered CE reduced regret by **0.014 dB**. The 95% paired
object-bootstrap range was **−0.026 to −0.002 dB**. The context-additive model
on ten-tier whole-context holdouts also improved from **0.425 to 0.360 dB**
when only the fit loss changed. The effect varies across architectures.
For the fixed LVSM + pose head, ten-tier context regret went from **0.328**
with BCE to **0.350 dB** with ordered CE.

The validation-selected ten-tier results favored ordered CE over softmax by
**0.071 dB** on candidate views and **0.063 dB** on contexts. The paired
ranges for softmax minus ordered CE were **+0.048 to +0.096 dB** and
**+0.017 to +0.113 dB**, respectively. On whole objects the difference was
**0.009 dB**, with a range of **−0.029 to +0.049 dB**. Both CE arms improved
over BCE at five tiers on unseen objects, with regret reductions of
**0.055 dB** for ordered CE and **0.046 dB** for softmax.

### Class accuracy and gain magnitude

Softmax had the highest exact accuracy in all six rows. Its decoded gain
MAE was also lower than ordinal BCE in all six. It had the lowest MAE of
the three methods in five comparisons. On ten-tier context holdout, for
example, MAE was **0.462 dB** with softmax, **0.489 dB** with ordered CE,
and **0.503 dB** with BCE. The best gain estimate and the best camera
ranking came from different methods in that setting.

The softmax head can change candidate ordering when switching from
expected tier to expected dB. That change increased ten-tier softmax regret
from **0.386 to 0.404 dB** for contexts and from **0.351 to 0.395 dB** for
objects. The ordered head produces one score with a common set of
thresholds. This is a more constrained way to rank candidates. The
comparison supports that constraint for several of these holdouts and
leaves room for gains from flexible class probabilities when exact tier
or magnitude is the objective.

No validation-selected method recovered any of the **14 nonpositive gains**
under its posterior-median class decision in any holdout. The earlier
novelty heuristic still beats these classifiers on candidate-view holdout
(**0.159 dB** regret), and the earlier context-plus-residual regression
still beats them on whole objects (**0.294 dB**).

## Ten-tier accuracy within one class

Each cell gives the percentage of 3,400 held-out actions within one class of
the measured tier, using the **most probable tier / posterior median tier**.
Each action contributes once per holdout protocol. The same validation-selected
heads and fold-specific labels underlie the exact accuracies above.

| Holdout | Ordinal BCE | Ordered CE | Softmax CE |
| --- | ---: | ---: | ---: |
| Candidate views | 41.3% / 59.0% | 48.6% / 60.1% | 54.4% / 58.5% |
| Whole contexts | 50.6% / 63.2% | 55.1% / 64.6% | 60.6% / 64.1% |
| Whole objects | 47.3% / 60.6% | 51.0% / 62.4% | 59.3% / 62.4% |

The original ordinal BCE experiment chose checkpoints by validation BCE and
reported median-tier accuracy. On whole objects it scored 898/3,400 exactly
and 2,058/3,400 within one class. The matched BCE arm above uses validation RPS.

## Whole-object ranking and the regression learning curve

Ten-tier softmax CE, ordered CE and ordinal BCE achieved mean within-context
Spearman correlations of 0.464, 0.452 and 0.428 with validation-selected heads.
The corresponding validation-selected dB regression family achieved 0.407.
The context-plus-residual regressor achieved 0.444 and the lowest regret,
0.294 dB. The softmax-minus-residual difference in Spearman was +0.019,
with a 95% paired object-bootstrap interval of −0.018 to +0.054
(10,000 resamples, seed 77, fitted folds held fixed).

For the fixed LVSM + pose regressor, moving from 14 to 20–21 training objects
improved test MAE on 18 objects and worsened it on 16. The mean change was
+0.002 dB (paired interval −0.010 to +0.014). Context-plus-residual regression
improved ranking over the same step. Its MAE on 222 gains above 3 dB fell
from 1.685 to 1.575 dB, while MAE on the 2,373 gains between 0 and 1 dB
(excluding zero) rose from 0.307 to 0.345 dB. The experiment measures these
tradeoffs across nested training sets. It does not identify a causal effect
of any specific added object.

[Regression learning curves](../../cluster_34_heads/results/learning_curves.csv) ·
[Paired size changes](../../cluster_34_heads/results/paired_size_changes.csv) ·
[Matched regression and ordinal scores](../results/comparison.csv)

## Design

Reused the 34-object corpus, frozen features, and the full training splits from
the ordinal study. Candidate-view, context, and object holdouts are each
evaluated on five folds spanning 3,400 test actions. The same fold-specific dB
cutoffs and class means apply to all methods. They come entirely from training
labels. Tier 0 is nonpositive gain. The remaining positive gains form five or
ten equally populated tiers on the training reference.

| Method | Output | Fit loss |
| --- | --- | --- |
| Ordinal BCE | One score per candidate and ordered cumulative thresholds | Mean binary cross-entropy over threshold exceedances |
| Ordered CE | The identical one-score head and ordered thresholds | Negative log probability of the true class, using differences of adjacent cumulative probabilities |
| Softmax CE | One logit per class on the same input features and representation layers | Standard multiclass cross-entropy |

The ordinal BCE and ordered CE arms share the same network, threshold
initialization, input normalization, and hyperparameter grids. Their
comparison isolates the training loss within that output parameterization.
Softmax CE also changes the final layer, so it tests the usual categorical
alternative. Its biases start from smoothed training-only class frequencies.

All arms select their epochs, hyperparameters, and LVSM head on the same
validation **ranked probability score**, which averages squared errors in
the predicted cumulative probabilities. This requires refitting the prior
ordinal BCE arm because the earlier study selected using validation BCE.
The primary camera ranking uses expected tier from the full prediction
distribution. An additional column in the results ranks by expected dB,
using the training class means. Exact accuracy uses the most probable
tier. Absolute tier error uses the posterior median. Test uncertainty ranges
resample objects while holding the fitted folds fixed.

Each of the 15 folds compares both tier scales and four model heads
(pose-only, LVSM MLP, LVSM + pose, and linear LVSM context + candidate).
The validation-selected family chooses among the three LVSM heads.
The comparison uses full-fold training pools and evaluates the loss
change on the three main holdouts.

[Previous ordinal and regression results](../SUMMARY.md) ·
[Exact folds](results/splits.json) · [Fit settings](results/settings.json) ·
[Validation-selected heads](results/selected_heads.csv)

## Reproduction and validation

From `Reconstruction-Gain-Predictor/`, run in the existing predictor
environment. The aggregation command only requires NumPy.

```bash
export PYTHONPATH=.:experiments/cluster_34_ordinal:experiments/cluster_34_heads:experiments/cached_gain_generalization
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
experiment=experiments/cluster_34_ordinal/cross_entropy
python "$experiment/run_comparison.py"
python "$experiment/analyze_comparison.py"
python "$experiment/verify_comparison.py"
```

Completed **360 fits**. The analysis independently checked train-only
calibration, split membership, and probability decoding for **244,800
held-out predictions**. All 360 new checkpoints replayed their dB
predictions exactly. The 120 matching older BCE checkpoints reproduced a
further 81,600 previous predictions. A retrain through the original BCE
validation path also reproduced all 680 held-out predictions from one
context fold exactly. All four targeted tests passed. The general
predictor suite had 36 passes, one CUDA skip, and three existing
migration/ranking CLI failures that reproduced without experiment imports.

[Run counts](results/completion.json) ·
[Analysis verification](results/analysis_audit.json) ·
[Checkpoint replay](results/checkpoint_audit.json)
