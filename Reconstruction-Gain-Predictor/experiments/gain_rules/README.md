# Current label rules and models

Since 2027-01-02 every model and baseline follows the rules in [gain_rules.py](../../src/data/gain_rules.py). Results made under other rules
are not comparable, and `baselines.evaluate` refuses their score files.

- **Classes:** 0 dB (redundant views only), 0–.25, .25–.5, .5–1, 1–2 and > 2 dB.
- **Dropped:** candidates with an average gain below 0 dB. They are neither trained on nor ranked.
- **Per-view models:** single test views with a gain below 0 are ignored in the loss and in single-view metrics. The candidate stays, and its average
  gain stays the signed mean over all 14 views.
- **Ranking:** Spearman and regret use the reconstructed candidates only.
- **One seed:** 77.

## Models

| Model | Predicts | Features of the context views |
| --- | --- | --- |
| `hl_reg_wide` | average gain | DA3, DINOv3, LVSM |
| `hl_reg_wide_da3` | average gain | DA3 |
| `per_view` | gain on each of the 14 test views, given their cameras | DA3, DINOv3, LVSM |
| `per_view_da3` | the same | DA3 |

All four use the DA3 readout, visual hull and projected depth for the candidate. Networks: [METHODS.md](../fastgs_ijkl_split/METHODS.md) and
[per_view_gain](../per_view_gain/README.md).

## Train everything on the cluster

[`cluster/jittered.sh`](../../cluster/jittered.sh) goes from the sweeps to scored models: the four models above and the pose
baselines of [baselines/learned.py](../../baselines/learned.py). Training uses 1,500 objects (all sweeps up to M–Q except I–L), validation I/J, test K/L.

```bash
export JITTER_ROOT=/scratch/vc17/$USER    # optional: write new files to another scratch folder than the sweeps
bash cluster/jittered.sh --check     # login node; submits nothing
bash cluster/jittered.sh             # builds the benchmark, submits one job; run again to resume
```

It needs the DA3 and DINOv3 installation of [feature_extraction.md](../../docs/feature_extraction.md), the LVSM weights and about 30 GB on scratch. If run
folders of older sweeps are gone from scratch, `--check` prints the command that downloads them. Options are at the top of the script.

VIN-NBV is left out for now. Its point clouds are stored, so `TRAIN_VIN=1 bash cluster/jittered.sh` can train it later. The `lvsm` baselines need
`LVSM_DECODE=1`, which extracts everything again.

**Fully jittered features.** Before, only the pose inputs moved, and the features stayed those of the true cameras. Now every training context has
the true cameras and four jittered copies, and DA3, the LVSM encoder, hull, depth, texture and the VIN-NBV point clouds are computed again for each.
Every training step draws one copy per context. DINOv3 sees no camera. The caps are set separately for candidates and context cameras
(`JITTER_CANDIDATE`, `JITTER_CONTEXT`), by default half a lattice radius (about 5°) for both, see [Jitter caps](#jitter-caps).
Validation and test are never jittered.

Then, on the workstation (`RUN` is the folder the script printed):

```bash
bash cluster/pull_sweeps.sh                     # all 19 sweeps; finished ones are only checked
python -m baselines.build_data                  # data/fastgs-1900
O=baselines/output/gain_rules_20270102-fastgs-1900
rsync -a USER@HOST:$RUN/models/ $O/
cp -r baselines/output/gain_rules_20270102-fastgs-ijkl-full/{fisherrf,farthest,nearest_test_camera,unseen_hull_pixels,unseen_hull_surface,vin_nbv_rri} $O/
python -m baselines.evaluate --model hl_reg_wide=$O/hl_reg_wide/scores.pt
python -m baselines.classes
```

The copied baselines do not depend on the training data of the PSNR models, and validation and test are the same candidates as before.

## Older data, features of the true cameras

`fit_models.py` trains the four models on the workstation with the cached features of `data/fastgs-ijkl-full` (1,000 training objects). Only poses are jittered.

```bash
export FASTGS_IJKL_DATA=$PWD/data/fastgs-ijkl-full
python experiments/gain_rules/fit_models.py prepare
python experiments/gain_rules/fit_models.py fit per_view --threads 4      # one model per process
python experiments/gain_rules/fit_models.py save
```

`view_metrics.py` scores the single test views and `plot_class_errors.py` draws the error per class. `reuse_vin_nbv.py` converts the
earlier VIN-NBV scores.
Only `hl_reg_wide` and `hl_reg_wide_da3` were fitted this way. The two per-view fits were stopped, because the cluster job replaces them.

## Jitter caps

A lattice radius is half the angle to the nearest neighbouring camera, about 9.7°. **Used: half a radius (4.9°) for candidates and context cameras** (decided
2027-01-02). `JITTER_CONTEXT=0.1` would move the context cameras less; the reasons for and against:

- **Candidates have no image**, so all features stay consistent with the moved camera. Only the label belongs to the original position. Neighbouring
  cameras, two radii apart, differ by a median of .12 dB, and the error at half a radius is a fraction of that. A full radius roughly doubles it.
- **Context images were taken by the original camera.** Moving it contradicts the image, and validation and test have no such error.

Change of the DA3 features by context jitter, in standard deviations (three validation contexts with 3, 5 and 8 views, CPU):

| Context cap | Readout (`visible`) | Projected depth | Surface points confirmed by two or more views |
| --- | --- | --- | --- |
| 0.1 (1.0°) | .08 | .15 | −1 percentage point |
| 0.25 (2.4°) | .14 | .25 | −3 |
| 0.5 (4.9°) | .23 | .42 | −7 |
| 1.0 (9.7°) | .63 | .55 | −14 |

For comparison: candidate jitter of 0.5 changes them by .15 and .29, and CPU against GPU precision alone by .05 and .09. The visual hull hardly reacts
(.08 at a context cap of 0.5, 36 contexts). This measures the input features only. Which cap trains the better model has not been tested.
