# Predicting the gain on each test view

> **Old label rules, do not compare with current results.** Since 2027-01-02 the classes are 0 (redundant views only), 0–.25, .25–.5, .5–1, 1–2
> and > 2 dB, candidates with an average gain below 0 dB are dropped everywhere, and models of single test views ignore views below 0 dB
> ([rules](../../src/data/gain_rules.py), [current results](../../baselines/BASELINES.md)). Everything below was made before that, with other classes, with the
> candidates at or below 0 dB in the rankings, and with seeds 77–79. `views_poses` was retrained as `per_view` in [gain_rules](../gain_rules/README.md).

Until now every model predicted the PSNR gain averaged over the 14 test views (8 cube corners, 6 cube faces). Here the best of them,
`hl_reg_wide` ([methods](../fastgs_ijkl_split/METHODS.md), §13), predicts the 14 single gains. Two questions: does this help the average, and does the model need the test camera poses?

## Result (2026-12-27, test K/L, 200 objects, seeds 77-79)

| Arm | Test poses | Target | Average gain: Spearman / regret (dB) | Top-1, dynamic tiers | Single views: Spearman / regret (dB) | View-specific R² |
| --- | --- | --- | --- | --- | --- | --- |
| `views_poses` | yes | 14 gains | **.687 / .129** | **63.6 %** | **.593 / .173** | **.70** |
| `views_noposes` | no | 14 gains | .656 / .143 | 63.0 % | .562 / .231 | .59 |
| `mean_poses` | yes | average | .658 / .146 | 62.0 % | .236 / 1.128 | 0 |
| `mean` (`hl_reg_wide` refitted) | no | average | .669 / .141 | 62.6 % | .236 / 1.123 | 0 |
| `hl_reg_wide`, saved checkpoints | no | average | .665 / .149 | 62.6 % | .233 / 1.131 | 0 |
| Candidate closest to the test view | yes | - | - | - | .360 / .296 | - |
| True average gain | - | - | 1 / 0 | 100 % | .333 / .982 | 0 |

Paired object bootstrap on the average gain, difference [95 % interval]:

| `views_poses` minus | Spearman, test | Regret (dB), test | Spearman, I/J | Regret (dB), I/J |
| --- | --- | --- | --- | --- |
| `mean` | +.019 [.010, .028] | -.011 [-.025, .002] | +.017 [.009, .026] | -.003 [-.016, .010] |
| `mean_poses` | +.029 [.021, .038] | -.017 [-.031, -.003] | +.024 [.015, .032] | -.006 [-.018, .007] |
| `views_noposes` | +.031 [.023, .039] | -.013 [-.026, -.000] | +.041 [.032, .052] | -.020 [-.036, -.004] |

- **`views_poses` is the best model on this benchmark** when the evaluation cameras are known. The [baselines](../../baselines/BASELINES.md) list it as `per_view`.
- **Single views are predictable.** `views_poses` explains 70 % of the variation that averaging removes, and beats the
  closest-candidate rule by +.234 Spearman and -.124 dB regret.
- **The average gains a little.** The ranking improves on both splits. The lower regret against `mean` is not significant.
- **The single-view targets help, not the poses alone.** `mean_poses` is the same network and does not beat `mean`.
- **Poses help, but are not strictly needed on this corpus,** for the reason below.

## Test cameras the model never trained on (2026-12-27, `heldout_views.py`)

`views_poses` trained on some of the 14 views and scored on the others, test K/L, seeds 77-79. Spearman / regret (dB) on the held-out views:

| Trained on | Scored on | Held out | Trained on all 14 | Closest candidate | Nearest training view | `mean` |
| --- | --- | --- | --- | --- | --- | --- |
| 8 corners | 6 faces | .460 / .509 | .593 / .186 | .332 / .330 | .320 / 1.151 | .235 / 1.248 |
| 6 faces | 8 corners | .464 / .331 | .593 / .163 | .381 / .271 | .362 / 1.049 | .236 / 1.029 |
| 4 corners + 3 faces (`half_a`) | the opposite 7 | .504 / .265 | .592 / .162 | .373 / .263 | .338 / 1.198 | .270 / 1.127 |
| The opposite 7 (`half_b`) | `half_a` | .486 / .401 | .595 / .183 | .347 / .329 | .300 / 1.102 | .201 / 1.119 |

- **The model does adapt to new cameras.** It beats copying its prediction for the nearest training view by a wide margin, and explains
  41-52 % of the view-specific variation (69-73 % when trained on all views).
- **Much is lost on unseen cameras:** .09-.13 Spearman and .10-.32 dB regret, in every fold and on both splits.
- **It is not better than the simple rule at picking one view.** Spearman is .08-.14 above the closest candidate, but the regret is
  higher in three folds and equal in the fourth (+.002 [-.016, .020]). On I/J: higher in three, slightly lower in `half_a`.
- **The average gain needs the exact cameras.** Averaging 14 held-out predictions gives .509 / .169 (corners/faces) and .522 / .170
  (halves), against .669 / .141 for `mean`. The gain of `views_poses` on the average therefore holds for known test cameras only.

The held-out views do not enter the choice of training actions, the learning rate or the checkpoint. The folds train on 6 to 8
views instead of 14, so part of the loss may come from fewer training views rather than from the new cameras.

### Short look: angle inputs and test-camera jitter (2026-12-27, `angle_variants.py`)

One seed (77), 30 epochs, scored on I/J only. Spearman / regret (dB) on the held-out views. `angles`: angle from the test camera to the
candidate and its three nearest context cameras. `jitter`: test cameras moved by up to 10 degrees and rolled at random in training.

| Variant | Corners -> faces | Faces -> corners | Average gain from held-out predictions |
| --- | --- | --- | --- |
| base (`views_poses`, same budget) | .451 / .546 | .455 / .339 | .528 / .181 |
| angles | .447 / .400 | .460 / **.316** | .545 / **.172** |
| jitter | .479 / .383 | .471 / .417 | .516 / .185 |
| both | **.481 / .339** | **.474** / .352 | **.554** / .173 |
| Closest candidate | .309 / .395 | .361 / .311 | - |

Only `angles` lowers the regret in both folds (-.147 and -.022 dB). `both` is best on the faces and does not lower the regret on the corners
(+.014 [-.005, .032]). No variant beats the closest candidate in both folds, and all stay far from training on all 14 views
(.215 / .190 dB regret, three seeds, 100 epochs). With one seed, differences of a few hundredths of a dB are not reliable.

## Why the model without poses works at all

All its pose inputs are relative, so a turn of the whole camera set does not change them. But every object uses the same 100
lattice cameras, and in the 600 validation actions checked the context and candidate fit that lattice at one azimuth only
(`lattice_check.py`). A model that knows the lattice from training can therefore work out where the fixed test cameras are.
That the network does this is the likely explanation, not something we tested. It should not carry over to other camera layouts.

## Setup

- Labels: `view_labels.py` -> `<data>/view-gains.pt`. The 14-view means equal the manifest to 1.4e-6 dB. Each view index was matched to
  its camera by checking which camera's closeness to the candidate explains its gains best: all 14 match.
- `TestViewHead` (`baselines/per_view/model.py`): one shared head, queried once per test camera, no view index. Inputs per query: the test
  camera relative to the candidate and in the context frame, and the context views relative to it. No test image or base PSNR.
- Same inputs, regularization, training actions (mean gain above 0 dB, all 14 labels kept) and seeds in every arm. HL-Gauss bins from
  -2 to 10 dB (`mean`: -.2 to 8.2 as before). The jitter moves context and candidate cameras; test cameras stay exact.
- `mean_poses` averages the 14 output rows (logits) and is trained on the average gain.
- Checkpoints: lowest error of the predicted average gain on I/J, for every arm. `hl_reg_wide` originally used the validation RPS.
- Single-view metrics rank the ten candidates separately for each test view. Arms without single-view outputs use their average for
  every view. View-specific R²: variation left after removing candidate and view means within a context.
- Dynamic top-1 bins the predicted dB with the training quantiles, so it is not comparable with top-1 from summed tier probabilities.

## Limitations

- The model assumes that the evaluation cameras are known, and does clearly worse on cameras it never trained on (see above).
- `views_poses` reached its best epoch at 97-99 of 100, so it may not have converged.
- `views_noposes` writes 14 outputs from the same 32 hidden units; a wider head was not tried.
- `views_poses` is also a larger network than `mean`. `mean_poses` controls for that.

## Run (workstation CPU, from this folder)

Needs `data/fastgs-ijkl-full/` with the [extracted features](../../docs/feature_extraction.md), the sweep downloads in `data/fastgs-all/hf/`, and the
`hl_reg_wide` checkpoints of [fastgs_ijkl_split](../fastgs_ijkl_split/README.md#reproduce-the-results).

```bash
python view_labels.py       # labels and checks, about 20 s
MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=4294967296 python train_views.py --workers 8
python lattice_check.py
MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=4294967296 python heldout_views.py --workers 8   # about 1.4 h
MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=4294967296 python angle_variants.py                 # about 15 min
python accuracy_fixed.py --cutoffs .2 .5 1 2   # optional: tier accuracy of the saved models for other class boundaries
```

With eight fits in parallel, a fit takes about 82 min with test poses and 14 min without, so the run takes about 1.5 h. A second call only rescores.
`python -m baselines.per_view.collect`, run from `Reconstruction-Gain-Predictor/`, turns the `views_poses` predictions into the score file of the
[`per_view` baseline](../../baselines/BASELINES.md#per-view-gain).
Outputs: `output/heldout/` and `output/run/` (`summary.csv`, `by_seed.csv`, `paired_deltas.csv`, `scores.pt`, checkpoints, curves).
