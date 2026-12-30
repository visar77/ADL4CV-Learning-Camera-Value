# Baselines for predicting the value of a camera

This file collects every baseline we have measured: how it works, what it scores, and how our best model compares.

**Task.** A FastGS reconstruction exists from 2–15 context views. For each of about 10 candidate cameras, predict how much
adding that one view would raise the PSNR, without seeing its image, and rank the candidates.

**Our method** (`hl_reg_wide`). Frozen DA3, DINOv3 and LVSM features of the context images are combined with the camera poses by a
small trained head, which predicts a distribution over the PSNR gain (HL-Gauss). It does not use the fitted reconstruction. Details are in
[METHODS.md](METHODS.md), §11 and §13.

## Comparison

All rows use the same data: validation is cohorts I/J, test is K/L, each with 200 objects, 600 contexts and 6,000 candidates.

- **Spearman**: rank correlation of the scores with the true gains within a context. Higher is better, 0 is chance.
- **Regret**: PSNR gain lost by taking the method's first choice instead of the best candidate, in dB. Lower is better.
- **Δ**: ours minus the baseline, a paired difference with its 95 % interval (10,000 bootstrap draws over objects). A positive Spearman
  difference and a negative regret difference favour our method.

Rows are sorted by test regret.

| Method | Trained | Needs | Spearman, test | Regret, test | Spearman, val. | Regret, val. | Δ Spearman, test | Δ Regret, test | Δ Spearman, val. | Δ Regret, val. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Ours (`hl_reg_wide`)** | yes | images, cameras | **.665** | **.149** | **.659** | **.137** | — | — | — | — |
| `pose_hull` | yes | images, cameras | .589 | .209 | .581 | .225 | +.075 [+.059, +.092] | −.059 [−.081, −.038] | +.078 [+.062, +.093] | −.087 [−.113, −.061] |
| Unseen hull surface | no | silhouettes, cameras | .375 | .234 | .368 | .262 | +.291 [+.252, +.330] | −.085 [−.108, −.062] | +.291 [+.255, +.326] | −.124 [−.155, −.095] |
| `pose_texture` | yes | images, cameras | .567 | .246 | .540 | .249 | +.098 [+.080, +.116] | −.097 [−.125, −.070] | +.119 [+.101, +.137] | −.111 [−.143, −.082] |
| VIN-NBV (our reimplementation) | yes | images, cameras | .437 | .251 | .403 | .278 | +.228 [+.205, +.251] | −.102 [−.124, −.081] | +.256 [+.231, +.280] | −.140 [−.169, −.113] |
| `pose` | yes | cameras | .554 | .261 | .530 | .280 | +.111 [+.091, +.130] | −.112 [−.136, −.090] | +.129 [+.109, +.148] | −.142 [−.178, −.108] |
| `lvsm` | yes | images, cameras | .511 | .287 | .496 | .287 | +.154 [+.134, +.174] | −.138 [−.164, −.113] | +.162 [+.145, +.179] | −.150 [−.182, −.118] |
| FisherRF | no | fitted reconstruction, cameras | .315 | .288 | .301 | .332 | +.350 [+.318, +.381] | −.139 [−.167, −.113] | +.358 [+.330, +.386] | −.194 [−.229, −.161] |
| `pose_lvsm` | yes | images, cameras | .511 | .290 | .506 | .285 | +.154 [+.135, +.173] | −.141 [−.168, −.115] | +.153 [+.135, +.170] | −.147 [−.182, −.114] |
| Farthest camera | no | cameras | .414 | .346 | .383 | .447 | +.251 [+.226, +.276] | −.197 [−.241, −.156] | +.276 [+.251, +.300] | −.310 [−.367, −.256] |
| Unseen hull pixels | no | silhouettes, cameras | .280 | .409 | .258 | .503 | +.386 [+.343, +.429] | −.259 [−.305, −.217] | +.401 [+.365, +.437] | −.365 [−.424, −.309] |
| Nearest evaluation camera | no | evaluation cameras, candidate camera | .270 | .480 | .272 | .510 | +.395 [+.362, +.428] | −.331 [−.387, −.277] | +.387 [+.357, +.417] | −.373 [−.435, −.314] |
| Random choice | no | nothing | 0 | .489 | 0 | .507 | +.665 [+.643, +.685] | −.340 [−.372, −.309] | +.659 [+.638, +.679] | −.370 [−.408, −.333] |

**Our method beats every baseline on both metrics and both splits, and all 48 intervals exclude zero.** Of the regret a random pick
incurs on test (.489 dB), our method removes 70 %, and the best baseline, `pose_hull`, 57 %.

- **The best baselines know what the context has not seen.** `pose_hull` has the lowest regret, and the unseen-surface score
  comes second on test without any training.
- **FisherRF has a lower regret than the farthest camera but a worse ranking.** Both differences are significant on both splits.
  Its test regret is about that of `lvsm`.
- **Good ranking and good first choices are different things.** The farthest camera has a higher Spearman than the unseen-surface score
  but a much higher regret.

### How fair the comparison is

- **The other trained baselines had a simpler training setup.** They use softmax over six classes, without pose jitter, HL-Gauss or the stronger
  regularization of our model. Part of our lead over them may therefore come from training rather than from the inputs. They have not been
  refitted with our setup.
- **Their top-1 accuracy is left out** because their classes differ from ours. Spearman and regret do not depend on the classes.
- **VIN-NBV is our reimplementation.** This row uses DA3 depth and our PSNR gains instead of the paper's ground-truth depth and Chamfer
  target. Only its schedule was chosen on validation: 200 epochs instead of the paper's 60, with the best epochs at 74 to 75.
  Trained on its own target with exact depth, it does worse here: Spearman .288, regret .337 dB
  (195 objects, see [rri_oracle](../rri_oracle/README.md)).
- **FisherRF was not tuned.** It runs with its published defaults.
- **Trained rows are means over seeds 77–79.** Refitting can move the means by up to .019 Spearman and .016 dB regret, which the intervals do
  not include. Every difference in the table is larger than that.

### By number of context views (test)

Each cell is Spearman / regret in dB. Only our method, VIN-NBV and the baselines without a trained head were split this way.

| Method | 2–3 views | 4–6 views | 8–15 views |
| --- | --- | --- | --- |
| **Ours (`hl_reg_wide`)** | .722 / .303 | .693 / .173 | .635 / .071 |
| Unseen hull surface | .385 / .368 | .543 / .276 | .249 / .150 |
| FisherRF | .424 / .465 | .427 / .392 | .221 / .159 |
| VIN-NBV (our reimplementation) | .600 / .415 | .513 / .301 | .345 / .152 |
| Farthest camera | .494 / .865 | .462 / .404 | .363 / .109 |
| Unseen hull pixels | .238 / 1.007 | .432 / .413 | .209 / .170 |
| Nearest evaluation camera | −.001 / 1.291 | .285 / .407 | .374 / .207 |

Our method leads in every group. Every regret is smallest with 8–15 views. The farthest camera's regret is high
with 2–3 views and second best with 8–15.

## Baselines without training

### Random choice

**How it works.** Picks a candidate uniformly at random. The regret is the exact expected value, not a simulation.

**Results.** Test: Spearman 0, regret .489 dB. Validation: Spearman 0, regret .507 dB.

### Farthest camera

**How it works.** Scores a candidate by the distance from its camera centre to the nearest context camera and picks the largest. It
uses only camera positions and assumes that a new viewpoint is worth more the farther it is from the existing ones.

**Results.** Test: Spearman .414, regret .346 dB. Validation: Spearman .383, regret .447 dB.

### Nearest evaluation camera

**How it works.** Picks the candidate closest in angle to one of the 14 cameras at which the PSNR is measured (8 cube corners, 6 cube
faces). This is a check, not a usable method: it exploits knowledge of the evaluation cameras. It tests whether the
gain only reflects how close a candidate is to them.

**Results.** Test: Spearman .270, regret .480 dB. Validation: Spearman .272, regret .510 dB.

Its regret is close to random, so closeness to an evaluation camera alone explains little of the best choice. On the
[older labels](#older-measurements-not-comparable), which used only the 8 corners, it was much stronger, but the objects differed as well.

### Unseen pixels of the visual hull

**How it works.** Carves a coarse 3-D shape (64³ voxels) from the silhouettes of the context images. The score is the fraction of
the object's pixels in the candidate view that show hull surface no context camera sees. `heuristic:novel_pixel_fraction` in the code.

**Results.** Test: Spearman .280, regret .409 dB. Validation: Spearman .258, regret .503 dB.

### Unseen surface of the visual hull

**How it works.** Uses the same carved shape, but counts surface instead of pixels: the unseen surface visible to the candidate as a fraction of
the whole hull surface. `heuristic:novel_surface_fraction` in the code.

**Results.** Test: Spearman .375, regret .234 dB. Validation: Spearman .368, regret .262 dB.

This is the strongest baseline without training.

### FisherRF

**How it works.** [FisherRF](https://github.com/JiangWenPL/FisherRF) works on the fitted Gaussian reconstruction. It
estimates how strongly each Gaussian parameter would be constrained by the candidate view (diagonal Fisher information, from gradients
of the rendering), divides this by the information the context views already provide, and sums over all parameters. The largest
sum wins. It needs no candidate image, but unlike all other methods here it needs the finished 30,000-step reconstruction. Scoring
a context took a median of 0.115 s on the GPU once that reconstruction existed.

**Results.** Test: Spearman .315, regret .288 dB. Validation: Spearman .301, regret .332 dB.

All 1,200 contexts were scored without errors. As a check that the reconstructions were read correctly, FisherRF's own
renderer reproduced a training view with a median PSNR of 47.4 dB (minimum 32.6).

## Trained baselines

All except VIN-NBV predict one of six gain classes with a small head (32 hidden units) trained on the same objects as our model, and rank by
the expected class.

### VIN-NBV (our reimplementation)

**How it works.** [VIN-NBV](https://arxiv.org/abs/2505.06219) projects a point cloud of the context views (here from DA3 depth) into the
candidate camera as normals, view counts and depth. A CNN encodes this image and predicts one of 15 ordered gain classes. No code or
weights are published, so we rebuilt it from the paper and trained it on our PSNR gains. Details and departures from the paper are in
[vin_nbv](../vin_nbv/README.md).

**Results.** Test: Spearman .437, regret .251 dB. Validation: Spearman .403, regret .278 dB. The three seeds reach a test Spearman of
.426 to .452 and a regret of .237 to .274. It ranks best with 2–3 context views (.600) and worst with 8–15 (.345).

### `pose`: cameras only

**How it works.** Each context camera is expressed relative to the candidate camera, encoded by a small shared layer, and pooled over the
context (mean and maximum). It sees no images, so it shows how much camera placement alone explains.

**Results.** Test: Spearman .554, regret .261 dB. Validation: Spearman .530, regret .280 dB.

### `pose_texture`: cameras and image texture

**How it works.** `pose` plus 8 texture statistics of the context images, such as gradient strength and colour variation. Two of
them cover only the part of the surface that the candidate would see, located with DA3 depth.

**Results.** Test: Spearman .567, regret .246 dB. Validation: Spearman .540, regret .249 dB.

### `pose_hull`: cameras and 3-D coverage

**How it works.** `pose` plus 30 coverage features: 10 from the visual hull (including the two scores above) and 20 from DA3 depth maps
projected into the candidate view, which describe how many context views support each image region.

**Results.** Test: Spearman .589, regret .209 dB. Validation: Spearman .581, regret .225 dB.

This is the strongest baseline overall.

### `lvsm`: imagined candidate view

**How it works.** LVSM is a frozen network for novel-view synthesis. It encodes the context images and decodes the candidate camera.
We stop before the pixels are produced, average the decoder tokens into one 768-D vector, and classify it with a small MLP.

**Results.** Test: Spearman .511, regret .287 dB. Validation: Spearman .496, regret .287 dB.

### `pose_lvsm`: cameras and the imagined view

**How it works.** The `pose` encoder with the same LVSM vector as an additional input.

**Results.** Test: Spearman .511, regret .290 dB. Validation: Spearman .506, regret .285 dB.

Adding the cameras to the LVSM vector brings no clear improvement.

## What is not in the table

**Variants of our own model.** Models that use DA3, DINOv3 or LVSM image tokens (`pose_da3`, `pose_dino`, `pose_lvsmtok` and others) are
steps towards our method. They are compared in [RESULTS.md](RESULTS.md).

**The model that sees the candidate image.** This is a reference for the difficulty of the task, not a baseline, because the image is
not available when a camera is chosen. It scores Spearman .663 and regret .150 dB on test, no better than our method. See [RESULTS.md](RESULTS.md), §9.

### Older measurements, not comparable

These used other objects, splits and labels (PSNR over the 8 corner cameras), so they must not be set against the table above.

**December 2026, test cohorts G/H (192 objects):**

| Method | Spearman | Regret (dB) |
| --- | --- | --- |
| Uniform random choice | — | .630 |
| Most novel camera (largest angle to the nearest context camera) | .378 | .526 |
| Nearest evaluation camera (8 corners) | .490 | .276 |
| Camera-only set encoder | .556 | .252 |
| LVSM vector with a 32-unit MLP | .515 | .263 |

**November 2026, 34 objects, five-fold test on unseen objects:**

| Method | Spearman | Regret (dB) |
| --- | --- | --- |
| Mean training gain for every candidate | — | .615 |
| Camera novelty score | .330 | .566 |
| Ridge regression on camera geometry | .256 | .538 |
| Camera-only head, regression | .273 | .518 |
| LVSM vector, ridge regression | .327 | .406 |
| LVSM vector, MLP regression | .347 | .416 |
| LVSM vector and cameras, regression | .345 | .398 |
| LVSM, separate context mean and candidate deviation | .444 | .294 |

Sources: [fastgs_extended_data](../fastgs_extended_data/README.md), [cluster_34_heads](../cluster_34_heads/README.md) and
[cluster_34_ordinal](../cluster_34_ordinal/PAPER_EXPERIMENTS.md).

## Reproducing the table

From `Reconstruction-Gain-Predictor/`, about 2 minutes on the CPU, no training:

```bash
python experiments/fastgs_ijkl_split/baselines_table.py --output experiments/fastgs_ijkl_split/output/baselines-vin-200 \
  --vin-scores data/fastgs-ijkl-full/vin-scores-200.pt
```

It replays the saved models and scores, stops if a replay differs from the stored results, and writes `summary.csv`,
`paired_deltas.csv` and `by_context_size.csv`. The nearest-evaluation-camera row was measured for this file and has no earlier result to
check against.
