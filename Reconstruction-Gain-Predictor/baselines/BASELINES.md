# Baselines for predicting the value of a camera

**Task.** A FastGS reconstruction exists from 2–15 context views. For each of about 10 candidate cameras, predict how much adding
that one view would raise the PSNR, without seeing its image, and rank the candidates.

This folder holds every baseline, the code that compares them with a model, and the results. It uses only the shared predictor code
(`src/`, `cluster/`, `dataset.py`, `lvsm_features.py`, `train.py`), so it works on any branch that has those. One exception: `per_view` is trained by
[per_view_gain](../experiments/per_view_gain/README.md). Run all commands from
`Reconstruction-Gain-Predictor/`.

**Label rules since 2027-01-02** ([gain_rules.py](../src/data/gain_rules.py)), for every model and baseline:

- Six classes by PSNR gain: 0 dB (redundant views only), 0–.25, .25–.5, .5–1, 1–2 and > 2 dB.
- Candidates with an average gain below 0 dB are dropped from training, checkpoint selection, class metrics and rankings.
- Models that predict single test views ignore the views with a gain below 0. The candidate stays, and its average gain is still the signed
  mean over all 14 views.
- Spearman and regret rank the reconstructed candidates only, not the redundant views. One seed (77).

Score files carry the name of the rules, and `baselines.evaluate` refuses files without it. **The tables under [Results](#results) are older:** other
classes, all candidates ranked, three seeds, 1,000 training objects. Do not compare new numbers with them.

**Data since 2027-01-02:** `data/fastgs-1900`, 1,900 objects with cohorts M–Q added to training (1,500 / 200 / 200). Validation and test did not change.

- [Compare your model](#compare-your-model)
- [Results](#results)
- [Methods](#methods)
- [Run the baselines](#run-the-baselines)
- [Files](#files)

## Compare your model

1. Write a score file. Scores can be anything that ranks: dB, an expected class, a probability. Larger means a better candidate.

   ```python
   from baselines.data import load_benchmark, save_action_scores

   samples, indices, gains = load_benchmark()          # all actions, rows per split, true gains in dB
   def score(rows):                                    # called once for validation and once for test
       return my_model([samples[i] for i in rows])     # [actions], or [seeds, actions]
   save_action_scores("my-scores.pt", samples, indices, score)
   ```

2. Compare it, about 20 seconds on the CPU:

   ```bash
   python -m baselines.evaluate --model mine=my-scores.pt
   ```

This prints the tables and writes `summary.csv`, `by_context_size.csv` and `paired_deltas.csv` to `comparison/` in the folder of the score files.
`--model` can be repeated. Every action of `load_benchmark` needs a score.

**What has to be there.** The benchmark in `data/fastgs-1900/` and the baselines' score files in `baselines/output/<rules>-fastgs-1900/`. Neither is in
Git. Copy both to a new checkout or link them. `FASTGS_IJKL_DATA` points to another data folder. A baseline without a score file is left
out with a message.

## Results

**Old label rules, see the top of this page. Do not compare new numbers with these.**

Validation is cohorts I/J and test is K/L, each with 200 objects, 600 contexts and 6,000 candidates. Training uses the other sweeps
(1,000 objects, 30,000 candidates).

- **Spearman**: rank correlation of the scores with the true gains within a context. Higher is better, 0 is chance.
  A context in which a method scores all candidates the same counts as 0.
- **Regret**: PSNR gain lost by taking the method's first choice instead of the best candidate, in dB. Lower is better.

Both are averaged per object, then over objects. Trained rows are means over seeds 77–79. Rows are sorted by test regret.

| Method | Trained | Needs | Spearman, test | Regret, test | Spearman, val. | Regret, val. |
| --- | --- | --- | --- | --- | --- | --- |
| **`per_view`** | yes | images, cameras, evaluation cameras | **.687** | **.129** | **.677** | **.135** |
| **Our model (`hl_reg_wide`)** | yes | images, cameras | .665 | .149 | .659 | .137 |
| `pose_hull` | yes | images, cameras | .589 | .209 | .581 | .225 |
| `unseen_hull_surface` | no | silhouettes, cameras | .311 | .234 | .311 | .262 |
| `pose_texture` | yes | images, cameras | .567 | .246 | .540 | .249 |
| `vin_nbv` (our reimplementation) | yes | images, cameras | .437 | .251 | .403 | .278 |
| `pose` | yes | cameras | .554 | .261 | .530 | .280 |
| `lvsm` | yes | images, cameras | .511 | .287 | .496 | .287 |
| `fisherrf` | no | fitted reconstruction, cameras | .315 | .288 | .301 | .332 |
| `pose_lvsm` | yes | images, cameras | .511 | .290 | .506 | .285 |
| `vin_nbv_rri` (trained on its own target) | yes | images, cameras; object meshes for training and depth | .288 | .338 | .282 | .388 |
| `farthest` | no | cameras | .414 | .346 | .383 | .447 |
| `unseen_hull_pixels` | no | silhouettes, cameras | .222 | .409 | .200 | .503 |
| `nearest_test_camera` | no | evaluation cameras, candidate camera | .270 | .480 | .272 | .510 |
| `random` | no | nothing | 0 | .489 | 0 | .507 |

`hl_reg_wide` combines frozen DA3, DINOv3 and LVSM features of the context images with the camera poses. It is described in
[METHODS.md](../experiments/fastgs_ijkl_split/METHODS.md), §11 and §13. After [training it](../experiments/fastgs_ijkl_split/README.md#reproduce-the-results),
its rows come from
`python -m baselines.evaluate --model hl_reg_wide=experiments/fastgs_ijkl_split/output/hlgauss-combined-20261220/hl_reg_wide/scores.pt`.

**`per_view` is the best model on this benchmark.** It is `hl_reg_wide` extended to predict the gain on each evaluation view, and takes the poses of the
evaluation cameras as an extra input. It ranks better on both splits. Its regret is lower on test, but not measurably on validation.
**`hl_reg_wide` is the best model without that input:** it beats all other rows on both metrics and both splits. The differences are paired bootstraps
over objects (10,000 draws, 95 % intervals). All but the validation regret against `per_view` exclude zero:

| Our model minus | Spearman, test | Regret, test (dB) | Spearman, val. | Regret, val. (dB) |
| --- | --- | --- | --- | --- |
| `per_view` | −.023 [−.032, −.014] | +.020 [+.009, +.031] | −.018 [−.027, −.010] | +.003 [−.009, +.016] |
| `pose_hull` | +.075 [+.059, +.092] | −.059 [−.081, −.038] | +.078 [+.062, +.093] | −.087 [−.113, −.061] |
| `unseen_hull_surface` | +.353 [+.322, +.384] | −.085 [−.108, −.062] | +.347 [+.317, +.377] | −.124 [−.155, −.095] |
| `pose_texture` | +.098 [+.080, +.116] | −.097 [−.125, −.070] | +.119 [+.101, +.137] | −.111 [−.143, −.082] |
| `vin_nbv` | +.228 [+.205, +.251] | −.102 [−.124, −.081] | +.256 [+.231, +.280] | −.140 [−.169, −.113] |
| `pose` | +.111 [+.091, +.130] | −.112 [−.136, −.090] | +.129 [+.109, +.148] | −.142 [−.178, −.108] |
| `lvsm` | +.154 [+.134, +.174] | −.138 [−.164, −.113] | +.162 [+.145, +.179] | −.150 [−.182, −.118] |
| `fisherrf` | +.350 [+.318, +.381] | −.139 [−.167, −.113] | +.358 [+.330, +.386] | −.194 [−.229, −.161] |
| `pose_lvsm` | +.154 [+.135, +.173] | −.141 [−.168, −.115] | +.153 [+.135, +.170] | −.147 [−.182, −.114] |
| `vin_nbv_rri` | +.377 [+.343, +.410] | −.189 [−.226, −.153] | +.377 [+.347, +.406] | −.251 [−.299, −.207] |
| `farthest` | +.251 [+.226, +.276] | −.197 [−.241, −.156] | +.276 [+.251, +.300] | −.310 [−.367, −.256] |
| `unseen_hull_pixels` | +.443 [+.410, +.476] | −.259 [−.305, −.217] | +.459 [+.430, +.488] | −.365 [−.424, −.309] |
| `nearest_test_camera` | +.395 [+.362, +.428] | −.331 [−.387, −.277] | +.387 [+.357, +.417] | −.373 [−.435, −.314] |
| `random` | +.665 [+.643, +.685] | −.340 [−.372, −.309] | +.659 [+.638, +.679] | −.370 [−.408, −.333] |

- **The best baselines know what the context has not seen.** `pose_hull` has the lowest regret, and `unseen_hull_surface` comes second
  on test without any training.
- **Good ranking and good first choices are different things.** `farthest` has a higher Spearman than `unseen_hull_surface` but a much
  higher regret.
- **Closeness to an evaluation camera explains little of the best choice.** The regret of `nearest_test_camera` is close to random.
- **Adding the cameras to the LVSM vector brings no clear improvement** (`pose_lvsm` against `lvsm`).

### By number of context views (test)

Each cell is Spearman / regret in dB.

| Method | 2–3 views | 4–6 views | 8–15 views |
| --- | --- | --- | --- |
| `per_view` | .742 / .233 | .704 / .159 | .664 / .066 |
| **Our model (`hl_reg_wide`)** | .722 / .303 | .693 / .173 | .635 / .071 |
| `pose_hull` | .558 / .460 | .623 / .220 | .592 / .099 |
| `unseen_hull_surface` | .385 / .368 | .532 / .276 | .179 / .150 |
| `pose_texture` | .559 / .511 | .572 / .331 | .578 / .093 |
| `vin_nbv` | .600 / .415 | .513 / .301 | .345 / .152 |
| `pose` | .544 / .579 | .548 / .336 | .576 / .086 |
| `lvsm` | .451 / .633 | .492 / .338 | .544 / .123 |
| `fisherrf` | .424 / .465 | .427 / .392 | .221 / .159 |
| `pose_lvsm` | .446 / .673 | .501 / .339 | .545 / .112 |
| `vin_nbv_rri` | .236 / .769 | .439 / .366 | .241 / .150 |
| `farthest` | .494 / .865 | .462 / .404 | .363 / .109 |
| `unseen_hull_pixels` | .238 / 1.007 | .418 / .413 | .117 / .170 |
| `nearest_test_camera` | −.001 / 1.291 | .285 / .407 | .374 / .207 |
| `random` | 0 / .945 | 0 / .586 | 0 / .261 |

### Class accuracy of the trained heads

`pose`, `pose_texture`, `pose_hull`, `lvsm` and `pose_lvsm` predict one of six gain classes with boundaries at 0, .229, .417, .734 and
1.441 dB. Compare accuracy only with models that use the same boundaries.

| Method | Top-1, test | Top-2, test | RPS, test | Top-1, val. | Top-2, val. | RPS, val. |
| --- | --- | --- | --- | --- | --- | --- |
| `pose` | 50.1 | 79.3 | .087 | 51.3 | 77.8 | .091 |
| `pose_hull` | 53.7 | 82.0 | .080 | 53.8 | 81.1 | .082 |
| `pose_texture` | 55.7 | 83.4 | .077 | 55.0 | 81.1 | .081 |
| `lvsm` | 57.3 | 84.5 | .072 | 56.3 | 83.8 | .073 |
| `pose_lvsm` | 57.6 | 84.8 | .071 | 56.9 | 84.2 | .072 |

RPS is the ranked probability score of the predicted class distribution, lower is better.

### Rendering quality or geometry: the target of VIN-NBV

VIN-NBV was designed to predict the relative reconstruction improvement (RRI), the relative drop in Chamfer distance to the true surface.
Both targets were tested on 195 test objects. The outline of the other five did not match their images. Each cell is Spearman / regret.

| Ranked by | Trained on | PSNR gain (dB) | RRI |
| --- | --- | --- | --- |
| Our model | PSNR gain | **.662 / .151** | .404 / .122 |
| Our model | RRI | .336 / .333 | **.764 / .025** |
| VIN-NBV, DA3 depth | PSNR gain | .435 / .252 | .343 / .114 |
| VIN-NBV, exact depth | RRI | .288 / .337 | .757 / .025 |
| True RRI | – | .310 / .332 | 1 / 0 |

The rows of our model and the true RRI come from [rri_oracle](../experiments/rri_oracle/README.md).

**The target decides what a model is good at.** The true RRI itself is a weak guide to rendering quality, so no model trained on it can be
expected to rank PSNR gains well. On the RRI, our model and VIN-NBV do not differ measurably (Spearman +.007 [−.021, .034]).

### How fair the comparison is

- **The trained heads had a simpler training setup than our model.** They were trained without pose jitter, a regression target or its
  stronger regularization. Part of our lead over them may come from training rather than from the inputs. They have not been refitted
  with our setup.
- **VIN-NBV is our reimplementation.** `vin_nbv` uses DA3 depth and PSNR gains instead of the paper's true depth and Chamfer target. Only
  its schedule was chosen on validation.
- **FisherRF was not tuned.** It runs with its published defaults.
- **Refitting moves results.** Refits with the same seeds moved the seed means by up to .019 Spearman and .016 dB regret, which the
  intervals do not include. A refit on another machine or PyTorch version does not reproduce the stored weights exactly.
- **The test set has been looked at repeatedly.** No configuration was chosen on it, but it is no longer untouched.

## Methods

### Label and setup shared by all

- **Label.** Signed PSNR gain in dB: the PSNR of the reconstruction with the candidate minus that of the base, each averaged over 14
  held-out views (8 cube corners, 6 cube faces).
- **Inputs.** Context images (512×512 with alpha), context cameras and the candidate camera. The candidate image is never used.
- **Ranking.** Every candidate of a context is ranked, also those that lower the PSNR.

### Without training

| Name | Score of a candidate |
| --- | --- |
| `random` | None. The regret is the exact expected value, not a simulation. |
| `farthest` | Distance from its camera centre to the nearest context camera. |
| `nearest_test_camera` | Closeness in angle to one of the 14 evaluation cameras. This is a check of how much the evaluation cameras alone explain. |
| `unseen_hull_pixels` | Fraction of the object's pixels in the candidate view that show hull surface no context camera sees. |
| `unseen_hull_surface` | Unseen hull surface visible to the candidate, as a fraction of the whole hull surface. |

**Visual hull.** A 64³ voxel cube is carved from the context silhouettes: a voxel stays if it projects inside every silhouette. A 32×32
depth buffer per camera then decides which surface voxels each camera sees.

### FisherRF

[FisherRF](https://github.com/JiangWenPL/FisherRF) works on the fitted Gaussian reconstruction. It estimates how strongly each Gaussian
parameter would be constrained by the candidate view (diagonal Fisher information from the rendering gradients of position, colour, scale
and opacity), divides this by the information the context views already provide, and sums over all parameters. The largest sum wins.

- It needs no candidate image, but unlike all other methods it needs the finished 30,000-step reconstruction.
- Scoring a context took a median of 0.115 s on the GPU once that reconstruction existed.
- All 1,200 contexts were scored. As a check that the reconstructions are read correctly, FisherRF's own renderer reproduced a training
  view with a median PSNR of 47.4 dB (minimum 32.6).

### VIN-NBV (our reimplementation)

[VIN-NBV](https://arxiv.org/abs/2505.06219) scores a candidate from the point cloud of the views taken so far. We found no published code or
weights (2026-12-23), so call it "our reimplementation" in any table.

1. `depth.py` back-projects the DA3 depth of the context views and fuses it into one point cloud per context.
2. `model.py` projects the cloud into the candidate camera (512×512: normal, view count, depth). Local variance and the features are pooled to
   256×256 and encoded by a 4-layer CNN. The fractions of empty pixels inside and outside the convex hull of the projection and the
   number of context views are added. A 3-layer MLP with a CORAL output predicts one of 15 ordered classes.
3. `train.py` fits three seeds with AdamW, learning rate 1e-3 and cosine annealing. Candidates are ranked by the expected class.

| Point | Paper | Here (`vin_nbv`) | Reason |
| --- | --- | --- | --- |
| Target | relative Chamfer distance improvement | signed 14-view PSNR gain in dB | The comparison asks who predicts rendering gain best |
| Depth | true depth in the experiments, estimated depth allowed | DA3 with known cameras | Same inputs as our model |
| Epochs | 60 | 200, best at 74 to 75 | Lower validation loss for every seed; 60 epochs give .393 / .259 dB on test |
| Label clipping | tanh of the z-scores | none | Monotone, so equal-frequency classes do not change |
| Augmentation | none stated | candidate camera moved by up to half a lattice radius | Our standard regularization |
| Candidates at or below 0 dB | not applicable | left out of the fit, ranked in the evaluation | As for our model |
| Kept epoch | not stated | lowest validation loss | Test is scored once |

As in the paper, labels are z-scored per number of context views and cut into classes with equal counts, on the training split only.

The paper leaves these open, so they are our choices: normals from depth differences, in the candidate frame; depth divided by the camera
distance; view count from depth agreement within 2 %; voxels of 1/192 of the object diameter; discs of two pixels radius; 3×3 variance
windows; average pooling; a convex hull from 64 half planes; 3×3 convolutions with stride 2, group normalization and global average
pooling; batches of four objects.

**`vin_nbv_rri`** is the same network trained on the RRI with exact mesh depth, as in the paper's own experiments. The RRI is computed from the
original 3-D models (`rri/`): the true surface is what the 100 corpus cameras see together, and a capture is an ideal depth image.
Training uses plain point-to-point distances. 55 of 1,400 objects have an outline that does not match their images and are left out of
training. All candidates are still scored.

### Per-view gain

`per_view` is our model with one change: it predicts the gain on each of the 14 evaluation views, given their cameras, and ranks by the average
(`TestViewHead` in `per_view/model.py`). The frozen features, regularization and training actions are the same. No evaluation image is used.

- **Both changes are needed.** Given the evaluation cameras but trained on the average gain, the same network reaches .658 Spearman. Trained on the
  14 single gains without the cameras, it reaches .656. Neither beats `hl_reg_wide` refitted in the same way (.669).
- **Use it when the evaluation cameras are fixed and known,** as here. On cameras it was not trained on, its average gain ranks much worse
  (.51–.52 Spearman). Whether `hl_reg_wide` transfers better to other evaluation cameras was not tested.
- Details are in [per_view_gain](../experiments/per_view_gain/README.md).

### Trained heads

All five predict six gain classes: at or below zero, and the quintiles of the positive training gains. Candidates are ranked by the
expected class.

| Name | Head | Features |
| --- | --- | --- |
| `pose` | pose encoder | none, cameras only |
| `pose_texture` | pose encoder | 8 texture statistics of the context images, such as gradient strength and colour variation. Two of them cover only the surface the candidate would see, located with DA3 depth |
| `pose_hull` | pose encoder | 30 coverage features: 10 from the visual hull, 20 from DA3 depth projected into the candidate view (per image quadrant: how many views support it, their confidence and depth spread) |
| `lvsm` | MLP 768–32–6 | The LVSM embedding of the candidate camera |
| `pose_lvsm` | pose encoder | The same embedding |

- **Pose encoder** (`PoseGainHead`). Each context camera is expressed in the candidate frame (3 translation, 6 rotation values), encoded by a
  shared 16-unit layer and pooled over the views by mean and maximum. The logits are a linear layer on this summary plus a 32-unit MLP on the
  summary and the features.
- **LVSM embedding.** LVSM is a frozen network for novel-view synthesis. It encodes the context images and decodes the candidate camera. We stop
  before the pixels are produced and average the decoder tokens into 768 values.
- **Training.** Cross-entropy with label smoothing .1, AdamW (learning rate 3e-3, weight decay .1), batch size 128, dropout .2, 100 epochs,
  learning rate halved when validation stalls. The epoch with the lowest validation RPS is kept. Features are standardized on the
  training split.
- **Pose jitter.** The stored results were trained without it. `--pose-jitter 0.5` switches on the project's current default. Use another
  `--output` for it.

## Run the baselines

**Everything that is trained, in one go:** [`cluster/jittered.sh`](../cluster/jittered.sh) makes the features for `data/fastgs-1900` and trains the small
heads, VIN-NBV and our models on them, see [gain_rules](../experiments/gain_rules/README.md#train-everything-on-the-cluster). The steps below run
the methods one by one on the older data: 1,000 training objects and features from the true cameras only. Set `FASTGS_IJKL_DATA=data/fastgs-ijkl-full` for them.

Score files that exist do not have to be made again. Every step resumes or skips finished work.

| Step | Where | Command | Writes |
| --- | --- | --- | --- |
| Benchmark | workstation | `python -m baselines.build_data` | `view14.jsonl`, `split.json` |
| Coverage features | GPU | `sbatch baselines/coverage.sbatch` | `coverage.pt` |
| LVSM features | GPU | `lvsm_features.py`, see [feature_cache.md](../docs/feature_cache.md) | `lvsm-features.pt` |
| Heuristics | workstation | `python -m baselines.heuristics` | `farthest/`, `nearest_test_camera/`, `unseen_hull_*/` |
| Trained heads | workstation, CPU | `python -m baselines.learned` | `pose*/`, `lvsm/` |
| FisherRF | GPU, then workstation | see below | `fisherrf/` |
| VIN-NBV | GPU | see below | `vin_nbv/`, `vin_nbv_rri/` |
| Per-view gain | workstation, CPU, about 1.5 h | [`train_views.py`](../experiments/per_view_gain/README.md), then `python -m baselines.per_view.collect` | `per_view/` |
| Comparison | workstation | `python -m baselines.evaluate` | `comparison/` |

The first three write to `data/fastgs-ijkl-full/`, the others to `baselines/output/`. With a `tokens-v3.pt` from the [feature extraction](../docs/feature_extraction.md),
`python -m baselines.coverage --from-tokens <file>` replaces the GPU job for the coverage features.

`build_data` reads the downloads of all 19 sweeps under `data/fastgs-all/hf/<sweep>/` and writes `data/fastgs-1900/`. Download or update them with

```bash
bash cluster/pull_sweeps.sh
```

The reported numbers use the first 14 sweeps at revision `9ef092f9ae42c37234bf36be7ca0cab8e8b52a94`, which are unchanged in the current one.

Cluster jobs read and write `/scratch/vc15/$USER/fastgs-ijkl/` (`$data` below) and expect the manifest there as `all-psnr.jsonl`. It is
built from the sweep run folders on scratch, with `scratch=/scratch/vc15/$USER`:
`python -m cluster.all_sweeps_manifest --scratch $scratch --output $scratch/fastgs-ijkl`. Results are copied back by hand. DA3 has to be installed once on the login node:
`bash cluster/prepare.sh /scratch/vc15/$USER/da3-runtime-1.1`.

**FisherRF** needs the saved FastGS bases of sweeps I–L on scratch.

```bash
bash baselines/fisherrf/fisherrf.sbatch --prepare     # login node, once
sbatch baselines/fisherrf/fisherrf.sbatch             # then copy $data/fisherrf-scores.jsonl to data/fastgs-ijkl-full/
python -m baselines.fisherrf.collect                  # workstation
```

**VIN-NBV.** The clouds take 3 to 5 GB, an epoch about 32 s on the RTX 5090.

```bash
python -m baselines.vin_nbv.inputs                    # workstation, then copy vin-inputs.pt to $data
bash baselines/vin_nbv/vin_nbv.sbatch --check         # login node
VIN_EPOCHS=200 sbatch baselines/vin_nbv/vin_nbv.sbatch
# then copy $data/vin-nbv/run-200/scores.pt to baselines/output/vin_nbv/
```

**VIN-NBV on the RRI** needs Blender, the object files of all sweeps and `scipy`, which is in
`requirements.txt`. An environment set up before 2026-12-28 may lack it: `pip install scipy`. No other baseline needs it.

```bash
python -m baselines.rri.inputs                        # workstation, then copy rri-inputs.json to $data
bash baselines/rri/rri.sbatch --check                 # login node
sbatch baselines/rri/rri.sbatch                       # RRI labels and exact-depth clouds
VIN_TARGET=rri VIN_EPOCHS=200 sbatch baselines/vin_nbv/vin_nbv.sbatch
# then copy $data/vin-nbv/run-200-rri-exact/scores.pt to baselines/output/vin_nbv_rri/
```

## Files

```
baselines/
  data.py            benchmark, split, score file format
  ranking.py         Spearman, regret, paired bootstrap
  evaluate.py        comparison of all methods
  build_data.py      manifest and cohort split
  heuristics.py      methods without training
  learned.py         trained heads
  coverage.py        hull, depth and texture features (job: coverage.sbatch)
  fisherrf/          scoring on the cluster, conversion to a score file
  vin_nbv/           inputs, point clouds, network, training
  per_view/          network, conversion of its predictions to a score file
  rri/               RRI labels from the object meshes
  output/            results, not in Git
    <method>/scores.pt         one per method; trained heads also seed<S>.pt
    comparison/                summary.csv, by_context_size.csv, paired_deltas.csv
```
