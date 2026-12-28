# Reconstruction gains and cached LVSM heads on 34 objects

The linked files under `results/` and `output_cluster_34/` are generated and not tracked. The commands below recreate them.

The expanded cluster run contains **34 objects, 340 base reconstructions and
3,400 unique candidate actions**. In held-out-object tests, adding training
objects improved camera ranking more consistently than it improved the
accuracy of the predicted gain in dB. The context-plus-residual head gave the
best ranking and lowest camera-selection regret at the largest training size.

[Metric distribution report](../../../ObjaverseRenderer/experiments/metric_distributions/output_cluster_34/index.html) ·
[Learning curves](results/learning_curves.png) ·
[Same-size training subset diagnostics](results/training_subset_diagnostics.png) ·
[34-object refits](results/refit_34/fit_report.json)

## Metric distributions

All gains below are signed. Positive LPIPS gain means LPIPS decreased. P95 is
the 95th percentile across unique candidate actions.

| Cohort | Actions | Median PSNR gain (dB) | P95 PSNR gain (dB) | Median relative PSNR gain | Median SSIM gain | Median LPIPS gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original archive | 891 | 0.451 | 2.472 | 1.80% | 0.00452 | 0.00301 |
| Same nine objects in cluster | 900 | 0.440 | 2.841 | 1.81% | 0.00474 | 0.00307 |
| Additional 25 objects in cluster | 2,500 | 0.614 | 3.460 | 2.81% | 0.00665 | 0.00466 |
| All 34 cluster objects | 3,400 | 0.561 | 3.296 | 2.45% | 0.00594 | 0.00417 |

The additional objects have larger gains and lower absolute reconstruction
scores. Median candidate PSNR is **22.75 dB** for the additional 25, **25.32 dB**
for the same nine in the cluster, and **23.54 dB** overall. All 34 yield 14
negative PSNR, 31 negative SSIM and 68 negative LPIPS gains. Within-context
rank correlation between PSNR and SSIM gains is 0.741 across the 34, versus
0.779 in the archive. PSNR and LPIPS gains give 0.680 versus 0.689.

The original nine and the nine in the cluster share 576 lattice camera sets
with the same context and physical candidate IDs. All 90 overlapping contexts
have different held-out corpus fingerprints and base PSNR scores. The median
absolute PSNR-gain difference across those 576 actions is 0.047 dB. The archive
contains two evaluator hashes and the 34-object run contains one. Treat the
archive comparison as descriptive. The within-cluster cohort comparison uses
one evaluator and the same 30,000-base/3,000-candidate iteration budgets.
These adaptation gains include the effect of continued optimization.

[Signed gain CDFs](../../../ObjaverseRenderer/experiments/metric_distributions/output_cluster_34/compare_signed_gains.png) ·
[Absolute metric CDFs](../../../ObjaverseRenderer/experiments/metric_distributions/output_cluster_34/compare_candidate_scores.png) ·
[Cohort statistics](../../../ObjaverseRenderer/experiments/metric_distributions/output_cluster_34/comparison.csv) ·
[Overlap and provenance](../../../ObjaverseRenderer/experiments/metric_distributions/output_cluster_34/comparison.json)

## Held-out object training results

Each of five folds holds out 6–7 entire objects for testing and a separate
6–7 for validation. All 34 objects appear in test once. Each fold uses
three nested draws of 4, 9 and 14 training objects and one fit with all 20–21
eligible training objects. Every model uses the same splits. Validation MSE
selects ridge penalties and neural checkpoints. The targets are signed PSNR
change in dB. The models use camera geometry and frozen LVSM embeddings.
The same experiment families are present across object splits.

Each cell reports **MAE (dB) / within-context Spearman ρ**. Spearman measures
camera ordering within a base reconstruction, with the same weight for each
object. Regret is the measured gain of the best candidate minus the gain of
the selected candidate, averaged over contexts. Tied predictions use expected
uniform tie-breaking. The table shows the regret from the largest training
size.

| Head | 4 training objects | 9 | 14 | 20–21 | Regret (dB), 20–21 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train mean | 0.785 / — | 0.780 / — | 0.775 / — | 0.780 / — | 0.615 |
| Geometry ridge | 0.560 / 0.212 | 0.533 / 0.253 | 0.525 / 0.262 | 0.526 / 0.256 | 0.538 |
| Pose only | 0.531 / 0.185 | 0.513 / 0.226 | 0.499 / 0.244 | **0.499** / 0.273 | 0.518 |
| LVSM ridge | 0.558 / 0.228 | 0.526 / 0.278 | 0.513 / 0.306 | 0.502 / 0.327 | 0.406 |
| LVSM MLP | 0.569 / 0.234 | 0.527 / 0.291 | 0.506 / 0.327 | 0.507 / 0.347 | 0.416 |
| LVSM + pose | 0.546 / 0.244 | 0.518 / 0.308 | 0.505 / 0.345 | 0.507 / 0.345 | 0.398 |
| LVSM context + residual | 0.555 / 0.311 | 0.513 / 0.386 | **0.493** / 0.422 | 0.502 / **0.444** | **0.294** |

The context-plus-residual head fits candidate differences within the training
slates and uses pooled LVSM encoder features and base-camera geometry to
calibrate the context-level gain. Candidate inference takes one camera at a
time. From nine to 20–21 training objects, its regret fell **0.063 dB** and
Spearman rose **0.059**. Paired object bootstrap ranges are
**−0.101 to −0.029 dB** and **+0.043 to +0.074**, respectively. Its MAE change
was **−0.011 dB** with a range of **−0.055 to +0.043 dB**. LVSM ridge and MLP
improved MAE by 0.024 and 0.020 dB, respectively, over the same size range.
The largest context-plus-residual fit still has **1.575 dB MAE** on the 222
test actions whose measured gains exceed 3 dB. The bootstrap resamples objects
with the fitted splits held fixed and excludes variation from rerunning the
entire split design.

A separate test always trains first on the original nine object names using
**cluster** data. Five folds rotate the other 25 objects through test, and
training adds five or 15 of the remaining objects. For the context-plus-residual
head, MAE was **0.510 → 0.505 → 0.518 dB** and regret
**0.347 → 0.316 → 0.325 dB** at 9, 14 and 24 training objects. The paired
9-to-24 MAE range spans both directions (−0.027 to +0.044 dB). Starting
from these particular nine gave a flatter curve than starting from random
nine-object subsets in the all-object design.

[Learning curve data](results/learning_curves.csv) ·
[Paired size estimates](results/paired_size_changes.csv) ·
[Per-object scores](results/per_object.csv) ·
[Fold metrics](results/fold_metrics.csv) ·
[Exact split assignments](results/splits.json)

## Why some nine-object subsets worked better

For each fixed validation/test fold, eight training draws contain nine objects
each. The LVSM + pose head used the same initialization seed within a fold.
Its retrospective best-to-worst MAE spread ranged from **0.040 to 0.210 dB**
across folds. The largest difference was on fold 3, with seven fixed test
objects and 700 candidate actions.

| LVSM + pose on fold 3 | Lowest test MAE subset | Highest test MAE subset |
| --- | ---: | ---: |
| Test MAE (dB) | 0.344 | 0.554 |
| Training gains above 3 dB | 4.6% | 10.8% |
| Training P95 gain (dB) | 2.940 | 4.116 |
| Test bias for measured gains from 0 to 1 dB | +0.145 dB | +0.417 dB |
| Test MAE for measured gains above 3 dB | 0.973 dB | 0.898 dB |

The fixed test set had **4.9%** of gains above 3 dB and a **2.869 dB** P95.
The worse subset overpredicted the common small gains and was slightly more
accurate on the large ones. Across the five folds, training tail share and
test MAE have a within-fold rank association of **0.47** for LVSM + pose.
The relationship reverses in one fold. Label distributions are retrospective
diagnostics and change with object identity and the validation-selected
parameters. A causal effect of the gain mix alone remains unmeasured.

Picking the nine-object subset by validation MAE averaged **0.491 dB** test
MAE, versus **0.513 dB** across all eight draws, with the five folds equally
weighted. The test-selected hindsight best was **0.470 dB**. The subset CSVs
show the exact training objects, distribution gaps and gain-stratified errors.

[Eight draws per fold](results/nine_object_subsets.csv) ·
[Best and worst training subsets](results/subset_extremes.csv) ·
[Within-fold distribution associations](results/subset_associations.csv)

## Reproduce and verify

Run the distribution export first from the workspace root using Python with
NumPy and Matplotlib.

The export reads local cluster reconstruction results, the cluster manifest,
and the archived nine-object `ObjaverseRenderer/experiments/metric_distributions/output/actions.csv`.
It expects the reconstruction results in `cluster_34/results/` at the
workspace root and needs scores that include LPIPS, which the current
evaluator no longer writes. Training and refitting regenerate the local
checkpoints used for model replay.

```bash
python3 ObjaverseRenderer/experiments/metric_distributions/compare_cluster_34.py
```

From `Reconstruction-Gain-Predictor/`, use the predictor's PyTorch environment
for training, refitting and replay. The analysis command only needs NumPy and
Matplotlib and can use a separate environment.

```bash
export PYTHONPATH=.:experiments/cached_gain_generalization
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python experiments/cluster_34_heads/train_study.py
python3 experiments/cluster_34_heads/analyze.py
python experiments/cluster_34_heads/refit.py
python experiments/cluster_34_heads/verify_outputs.py
```

Use `--output` on training and `--results` on the other three commands to
preserve earlier runs. Training audits all 4,080 manifest/cache identities
against the local copied camera metadata and **1,326 image hashes**, joins
all 3,400 scored candidates against the source distribution data, and
excludes 680 redundant base-view controls. The study uses 340 existing
encoder states. The manifest, cache and images are read from
`data/cluster_34/`. They were exported with an earlier manifest builder and
cannot be rebuilt with `dataset.py`. The manifest has three PSNR aliases and
cluster paths. Input preparation validates the aliases and rebases a temporary
manifest for the local loader.

Completed **630 model fits** and **409,500 saved held-out predictions**
across 90 training subsets. Prediction aggregation verifies membership and
recomputes each fold's MAE. Replay recovered 41,300 gains exactly from 70
saved fold checkpoints and independently checked single-candidate inference.
The `results/refit_34/` report describes CPU research checkpoints fitted on
all 34 objects with hyperparameters fixed from fold validation and verified
training-fit receipts. Use the held-out tables for generalization estimates.
The research checkpoints use the input builders in this folder and have
their own format. Source data and the frozen LVSM cache were reused in place.

[Data audit](results/data_audit.json) · [Run counts](results/completion.json) ·
[Checkpoint replay](results/verification.json) ·
[Refit training metrics](results/refit_34/fit_report.json)
