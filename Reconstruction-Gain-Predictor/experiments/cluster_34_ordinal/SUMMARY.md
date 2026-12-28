# Ordinal and regression targets for camera gain prediction

The linked files under `results/` are generated and not tracked. The commands below recreate them.

These studies compare five and ten positive tiers. The current classifier in
`src/` uses five positive tiers plus tier 0.

On the 34-object corpus, **ten positive tiers were the better ordinal target
overall**. The ten-tier head usually recovered more of the gain magnitude
and gave the lowest selection regret of the validation-selected classifiers
on all three holdouts. For the same LVSM + pose architecture, ordinal training
improved ranking on unseen contexts and unseen objects. The earlier
context-plus-residual regression stayed strongest for selecting cameras
on whole unseen objects, with **0.294 dB regret**. A simple novelty heuristic
was strongest on the full candidate-view holdout, with **0.159 dB regret**.

[All results](results/comparison.csv) · [Held-out comparison figure](results/held_out_comparisons.png) ·
[Learning curves](results/learning_curves.png) · [Subset diagnostics](results/same_size_subsets.png)

## Baseline for the next experiments

On the 11-class whole-object holdout, pose-only softmax reached 27.06% exact
accuracy and 0.433 Spearman. Adding frozen LVSM to the same pose architecture
reached 28.32% and 0.459. The paired intervals for both improvements
included zero. Camera-selection regret fell from 0.434 to 0.364 dB, with a
paired reduction interval of 0.021 to 0.118 dB.

The three LVSM architectures differed by about one percentage point in
exact accuracy under softmax CE. On the LVSM MLP, the original switch from
scalar ordinal BCE to softmax CE increased exact accuracy by 5.21 percentage
points. That comparison changes the output layer as well as the loss. The
follow-up shared-output comparison found no clear winner between the losses
at full training size, and widening the pose-aware head from 32 to 128 units
gave no clear advantage.

We will use the **32-unit LVSM MLP** as the simple baseline and keep pose-only
as a control. The next experiments will test better use of the frozen LVSM
features and changes to how the classifier is trained, using the same
held-out objects and ranking metrics.
[Paper discussion](PAPER_EXPERIMENTS.md#contribution-of-frozen-lvsm-features-and-baseline-for-follow-up-experiments) ·
[Loss comparison](cross_entropy/results/comparison.csv) ·
[Width study](width_learning_curves/README.md)

## Matched results by holdout

Every cell in the target columns reports **gain MAE in dB / within-context
Spearman ρ / selection regret in dB**. Each target uses LVSM heads selected
independently on the validation fold. This table compares the practical model
families. The next table fixes the architecture to isolate the target choice.

| Held-out unit | Matched dB regression | 5 positive tiers + 0 | 10 positive tiers + 0 | Random regret (dB) | Novelty regret (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate views | **0.416** / 0.070 / 0.263 | 0.521 / 0.186 / 0.204 | 0.500 / **0.194** / **0.199** | 0.281 | 0.159 |
| Whole contexts | **0.459** / 0.424 / **0.315** | 0.515 / 0.440 / 0.375 | 0.503 / **0.442** / 0.326 | 0.615 | 0.566 |
| Whole objects | 0.518 / 0.407 / **0.362** | 0.530 / 0.425 / 0.383 | **0.510** / **0.429** / 0.372 | 0.615 | 0.566 |
| Whole objects, original nine first and expanded to 24 | **0.517** / 0.406 / 0.381 | 0.579 / 0.414 / 0.400 | 0.558 / **0.441** / **0.368** | 0.654 | 0.626 |

The ten-tier models reduced regret relative to random by **29% on candidate
views, 47% on whole contexts, and 40% on whole objects**. The candidate-view
test has 1,326 ranked slates containing only the held-out candidates. Whole
context and object tests have 340 ranked slates of ten candidates each.
Compare models within a row or normalize against the row's random baseline.

When regression and ordinal heads use the same **LVSM + pose** architecture,
the comparison is as follows. The nine-object archive is shown in the same
units and with the same named architecture. Its 899 actions come from earlier
reconstruction runs and a different corpus. Target effects come from the
matched 34-object columns.

| Held-out unit | Earlier nine-object dB regression | Matched 34-object dB regression | 34-object 5 tiers + 0 | 34-object 10 tiers + 0 |
| --- | ---: | ---: | ---: | ---: |
| Candidate views | 0.451 / 0.219 / 0.123 | 0.554 / 0.072 / 0.245 | 0.594 / 0.108 / 0.244 | 0.593 / 0.108 / 0.251 |
| Whole contexts | 0.392 / 0.352 / 0.323 | 0.501 / 0.353 / 0.399 | 0.536 / 0.438 / 0.356 | 0.524 / 0.443 / 0.320 |
| Whole objects | 0.452 / 0.258 / 0.361 | 0.507 / 0.345 / 0.398 | 0.542 / 0.428 / 0.363 | 0.522 / 0.437 / 0.358 |

For whole contexts, switching this head from regression to ten tiers reduced
regret by **0.079 dB** with a 95% paired object-bootstrap range of **−0.125 to
−0.034 dB**. On whole objects, Spearman increased by **0.092** with a range
of **+0.062 to +0.125**. The −0.041 dB change in object-holdout regret had a
range of **−0.085 to +0.002 dB**. In both settings the regression head had
lower gain MAE. Across validation-selected head families the paired
ten-tier versus regression regret ranges spanned zero for both context and
object holdouts. There is evidence for a ranking benefit for particular
architectures and splits.

The complete head comparison below reports **selection regret in dB** at
full training size. The old context-plus-residual method retains its lead
on unseen objects. The additive ordinal head is consistently selected for
view holdout, and validation chooses among multiple architectures for
context and object holdouts.

| Head | Target | Held-out views | Held-out contexts | Held-out objects |
| --- | --- | ---: | ---: | ---: |
| Pose only | dB | 0.221 | 0.524 | 0.518 |
| Pose only | 5 tiers | 0.193 | 0.422 | 0.448 |
| Pose only | 10 tiers | 0.195 | 0.418 | 0.410 |
| LVSM MLP | dB | 0.253 | 0.421 | 0.416 |
| LVSM MLP | 5 tiers | 0.280 | 0.375 | 0.353 |
| LVSM MLP | 10 tiers | 0.272 | 0.318 | 0.374 |
| LVSM + pose | dB | 0.245 | 0.399 | 0.398 |
| LVSM + pose | 5 tiers | 0.244 | 0.356 | 0.363 |
| LVSM + pose | 10 tiers | 0.251 | 0.320 | 0.358 |
| LVSM context + candidate additive | dB | 0.247 | 0.348 | 0.418 |
| LVSM context + candidate additive | 5 tiers | 0.204 | 0.393 | 0.365 |
| LVSM context + candidate additive | 10 tiers | 0.199 | 0.386 | 0.374 |
| LVSM ridge | dB | 0.208 | 0.368 | 0.406 |
| LVSM context + residual | dB | 0.263 | **0.315** | **0.294** |
| Novelty | Geometric score | **0.159** | 0.566 | 0.566 |

The earlier nine-object experiment-ID holdout is a distinct design. Its
LVSM + pose result was **0.530 dB MAE, 0.185 Spearman, and 0.377 dB regret**.
The matched context folds here permit those experiment IDs in training for
other objects. The saved archive table includes the experiment-ID row for
reference.

[Nine-object archive results](results/historical_nine_archive.csv) ·
[Earlier 34-object regression study](../cluster_34_heads/README.md) ·
[Paired comparisons](results/paired_comparisons.csv)

## What explains the split and target differences

**Candidate views.** The same base reconstruction appears in training, so a
baseline using the mean of its known training gains achieved **0.334 dB MAE**.
It gives every candidate in the base the same score and has **0.281 dB
regret**. That gap illustrates how familiar contexts make absolute gain
easier to estimate while leaving camera ordering unresolved. The chosen
ten-tier head improved on the selected regression head's ranking, although
novelty remained better on the full view split. On the stricter slice of
**1,564 test actions** whose query RGB is absent from training and validation
contexts, ten-tier regret was **0.195 dB**, novelty was **0.219 dB**, and
selected regression was **0.257 dB** across **272** eligible slates. This
slice also changes the candidate pool, so its result supports view-transfer
sensitivity rather than a causal effect of RGB exposure. [View sensitivity](results/view_split_unseen_query_rgb.csv)

**Whole contexts.** The ten-tier LVSM + pose head raised Spearman from
**0.353 to 0.443** on fixed architecture and folds. Its context-mean MAE
increased from **0.405 to 0.439 dB**, which helps explain how camera ordering
improved while overall dB MAE rose. The original residual regression also
does well here because it explicitly fits candidate differences inside
training contexts. It achieved **0.315 dB regret**, compared with **0.320 dB**
for ordinal LVSM + pose and **0.318 dB** for ordinal LVSM MLP. Among contexts
with 10–15 base views, validation-selected ten-tier regret was **0.285 dB**,
versus **0.317 dB** for selected regression. [Results by base-view count](results/by_base_view_count.csv)

**Whole objects.** The ten-tier head improves the matched pose model's
ordering. The earlier context-plus-residual regression achieved **0.444
Spearman** and **0.294 dB regret**, the best fixed head here. Over all 34
objects, that model reduced regret by **52%** compared with random. The test
result supports keeping the residual regression as a strong comparator when
testing alternative ordinal architectures.

**Ten versus five positive tiers.** The ten-tier selected head had lower
decoded dB MAE and lower regret in each main holdout. Its context regret
decreased by **0.049 dB** relative to five tiers, with a paired interval of
**−0.077 to −0.024 dB**. The corresponding view and object intervals crossed
zero. One explanation is label resolution. On held-out objects, at least two
candidates tied for the highest measured tier in **75.0%** of slates with five
tiers and **55.6%** with ten. Choosing uniformly among those tied cameras
using their true tiers would incur **0.273** versus **0.162 dB** regret. The
trained head uses a continuous expected-tier score and can distinguish
cameras that share a hard class. [Tier resolution](results/tier_resolution.csv)

The ten-tier target preserves more high-gain information too. Across the
main folds, the training mean of the top tier was **2.57–3.04 dB** for five
tiers and **3.37–3.91 dB** for ten. Posterior-weighted dB predictions are
bounded by those values. For the validation-selected object-holdout heads,
MAE on the **222 gains above 3 dB** was **1.901 dB** for five tiers,
**1.603 dB** for ten, and **1.594 dB** for regression. Binning limits how much
the training loss can be driven by extreme magnitudes, and the top-tier
decoder still compresses the upper tail.

### Classification accuracy

These comparisons bin the matched LVSM + pose regression predictions using
the same fold thresholds. Each entry is **exact accuracy / mean absolute
tier error**. Compare ordinal and binned regression within the same scale.
Exact accuracy naturally changes with the number of possible classes.

| Holdout | Regression binned to 5 + 0 | Trained 5 + 0 | Regression binned to 10 + 0 | Trained 10 + 0 |
| --- | ---: | ---: | ---: | ---: |
| Candidate views | 33.3% / 0.968 | 36.0% / 0.900 | 17.5% / 1.998 | 20.6% / 1.810 |
| Whole contexts | 38.9% / 0.831 | 48.6% / 0.689 | 21.3% / 1.715 | 28.5% / 1.442 |
| Whole objects | 36.6% / 0.869 | 46.1% / 0.741 | 20.8% / 1.765 | 26.9% / 1.500 |

The validation-selected classifiers recovered **zero of the 14** actual
nonpositive examples in each main protocol at the posterior-median decision
rule. Tier 0 performance is unresolved at this sample size. The released
scores support ranking candidate views. A reliable decision to skip capture
requires separate evidence about nonpositive or negligible gains.
[Confusion matrices and class support](results/confusion_matrices.csv)

## Learning curves and training-subset composition

The table reports **dB MAE / selection regret in dB** for matched LVSM + pose.
The first design uses the same three nested subset draws as the earlier
regression study and averages them at 4, 9, and 14 objects. The second
always starts with the original nine names using their cluster labels and
adds objects from the same outer training pool. It evaluates on the other
25 objects.

| Object holdout design | Training objects | dB regression | 5 positive tiers + 0 | 10 positive tiers + 0 |
| --- | ---: | ---: | ---: | ---: |
| All 34 rotate through test | 4 | 0.546 / 0.449 | 0.599 / 0.446 | 0.586 / 0.421 |
| All 34 rotate through test | 9 | 0.518 / 0.427 | 0.566 / 0.413 | 0.556 / 0.393 |
| All 34 rotate through test | 14 | 0.505 / 0.398 | 0.551 / 0.365 | 0.536 / 0.358 |
| All 34 rotate through test | 20–21 | 0.507 / 0.398 | 0.542 / 0.363 | 0.522 / 0.358 |
| Original nine first | 9 | 0.512 / 0.396 | 0.547 / 0.432 | 0.530 / 0.432 |
| Original nine first | 14 | 0.510 / 0.366 | 0.564 / 0.319 | 0.543 / 0.345 |
| Original nine first | 24 | 0.526 / 0.389 | 0.580 / 0.394 | 0.566 / 0.381 |

For the ten-tier head, growing a random nine-object training set to 20–21
objects improved MAE by **0.034 dB**, Spearman by **0.064**, and regret by
**0.036 dB**. The paired regret range was **−0.067 to −0.003 dB**. Both
ordinal heads gained most of their ranking improvement by 14 objects.
Starting from the fixed historical nine, the best regret estimates occurred
at 14 objects and dB MAE increased across the ordinal learning curves.
The results depend on which objects are added and on the goal being measured.

Training composition mattered at fixed size. Across **eight nine-object
draws per test fold**, the ten-tier LVSM + pose head's best-to-worst regret
spread ranged from **0.124 to 0.149 dB**. Selecting the draw by validation
ordinal loss gave **0.356 dB** mean test regret versus **0.395 dB** across
all draws, with folds weighted equally. The retrospective test-selected
minimum averaged **0.326 dB**.

On one fixed fold, two training subsets gave **0.276 versus 0.400 dB** regret.
Their shares of gains above 3 dB were **6.0% and 10.8%**, compared with
**4.9%** in test. The latter head overpredicted the common gains up to 1 dB
by **0.536 dB**, versus **0.424 dB** for the former, and its large-gain
prediction error was lower. In a different fold the two most separated
regret scores came from subsets with almost the same high-gain share.
Across all folds, the within-fold rank association between training
high-gain share and regret was **0.40** for ten tiers and **0.17** for five.
These associations combine label mix and object composition.

[Size and target comparison data](results/comparison.csv) ·
[Same-size training subsets and gain profiles](results/same_size_subsets.csv) ·
[Per-object results](results/per_object.csv)

## Data and evaluation protocol

The cluster dataset contains 3,400 unique candidate actions from 340 contexts
on 34 Objaverse objects. Every context starts with a 30,000-step FastGS base
and compares ten independent 3,000-step adaptations. The target is candidate
PSNR minus base PSNR on the same eight rendering evaluation views. The frozen
LVSM encoder and decoder caches supply features derived from the base RGB,
calibrated base cameras, and candidate camera pose. The geometry controls
use cameras alone. The dataset contains 14 nonpositive actions. Repeated
base-camera controls are outside the candidate task.

| Holdout | Unit separated across train, validation, and test | Training at full size | Test candidate slate |
| --- | --- | --- | --- |
| Candidate views | Global query camera lattice ID | 1,870–2,108 actions from 34 objects | Held-out candidates within familiar contexts |
| Whole contexts | Entire object/experiment base reconstruction | 2,040 actions from 204 contexts | Ten candidates from each unseen context |
| Whole objects | Entire object and all its contexts | 2,000–2,100 actions from 20–21 objects | Ten candidates from each unseen context |
| Original nine first | Entire object, with the original nine names always eligible for training | 2,400 actions from 24 objects at maximum size | Ten candidates from each of 25 new objects rotated through test |

Each protocol uses five disjoint test folds. The first three protocols test
every action once. The original-nine protocol tests all 2,500 actions from
the other 25 objects once. The view/context fold algorithms come from the
nine-object study. The object folds, repeated subsets, and historical-nine
assignments are identical to the earlier 34-object regression study.

The view split shares the base contexts by design. A globally held-out query
camera ID can still occur as a base camera whose RGB was used in another
context. This occurs for 1,836 of 3,400 test actions with respect to the
training contexts. A sensitivity analysis keeps queries whose RGB is absent
from both training and validation contexts. The context split shares object
identity and experiment template, and allows overlap in constituent RGB
images. Object holdout separates both object and context RGB. Each tests a
different kind of transfer.

## Targets and matched heads

Tier 0 is fixed at a measured gain of zero or below. For each outer fold, the
positive gains of its **full training pool** supply the decile cutoffs. Every
second boundary yields the quintile scale. Training subsets, validation and
test all use those same thresholds. The class means used to decode
probabilities back to dB come from that same training pool. Network feature
normalization and initial class proportions use only the examples in the
specific fitting subset. Validation labels select hyperparameters and
checkpoints. Test gains enter scoring after fitting. The smaller runs
therefore measure changes in head-fitting sample size with the scale already
calibrated on the full training pool.

The ordered classifier predicts (P(Y > k)) for each class boundary with a
shared scalar score and learned ordered offsets. Its loss is the average
binary cross-entropy over thresholds. It reports the posterior median tier
as its hard class and ranks cameras by expected tier. The decoded dB
prediction is the posterior-weighted mean of the training class means.
Binned regression applies the same cutoffs to the continuous regression score.
The study tests four ordinal heads, including the same **pose-only**, **LVSM
MLP**, and **LVSM + pose** scalar networks used by regression. The fourth is
a linear score over pooled encoder context features and candidate features.
Its matched regression uses ridge on those features. The earlier
context-plus-residual ridge model remains an additional regression comparator
and learns its separate candidate branch from within-context residuals.

**Gain MAE** evaluates predicted gain magnitude. **Within-context Spearman**
measures order among candidates in the same slate and then weights objects
equally. **Selection regret** is the measured gain of the best candidate
minus the measured gain achieved by the chosen candidate. Ties use uniform
tie-breaking. Regret uses only slates with at least two test candidates. Each
protocol has its own random and novelty baseline, since candidate count sets
the potential regret. The top-class accuracy for tier 0 uses its actual
support. Paired uncertainty ranges resample objects with the split and model
fits held fixed.

[Exact split assignments](results/splits.json) ·
[Physical split audit](results/split_audit.json) ·
[Training-only cutoffs and class counts](results/calibration_audit.csv) ·
[Data and cache audit](results/data_audit.json)

## Reproduction and verification

The run completed **800 ordinal fits** over 100 training subsets and 20
folds, reusing 630 matched earlier regression evaluations and running the
additional matched controls. Independent aggregation checked model and
test memberships, cutoffs, and class counts across **1,113,500 held-out
predictions**. All **160** saved full-fold ordinal checkpoints reproduced
**101,600** held-out dB predictions exactly and passed a single-candidate
replay and train-only normalization check. The general predictor tests gave
39 passes and one CUDA skip. Both targeted ordinal tests passed.

Run from `Reconstruction-Gain-Predictor/`. The training and replay commands
use PyTorch. Analysis and plots can run in a separate Python environment with
NumPy and Matplotlib. The saved 34-object regression outputs are the
reference predictions for the object and original-nine folds. Rebuilding
the historical comparison table uses the local nine-object
`cached_gain_generalization/results/summary.csv` and
`cached_gain_generalization/results/prediction_diagnostics/regression_summary.csv`.
Create both first with `run.py`, `summarize.py` and `diagnostics.py` in
`experiments/cached_gain_generalization/`, in that order. Without them
`analyze_ordinal.py` stops at this table, after it has written all others.

```bash
export PYTHONPATH=.:experiments/cluster_34_heads:experiments/cached_gain_generalization
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/cluster_34_ordinal/run_ordinal.py
python3 experiments/cluster_34_ordinal/analyze_ordinal.py
python3 experiments/cluster_34_ordinal/plot_results.py
python experiments/cluster_34_ordinal/verify_checkpoints.py
```

Training supports `--output` and the other commands support `--results`.
Within `results/folds/`, each fold contains its calibration, held-out
predictions and training traces. Training also writes local CPU checkpoints
at full fold training size.
These are research checkpoints. The replay script shows how to reconstruct
the score from the fixed cached features. Validation covers CPU head fitting
and replay over the existing cache.

[Per-fold metrics](results/fold_metrics.csv) ·
[Fit inventory](results/fit_inventory.csv) ·
[Run counts](results/completion.json) ·
[Prediction and calibration checks](results/analysis_verification.json) ·
[Checkpoint replay](results/checkpoint_verification.json)
