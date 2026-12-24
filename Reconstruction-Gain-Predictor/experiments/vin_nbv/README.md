# VIN-NBV baseline (our reimplementation)

[VIN-NBV](https://arxiv.org/abs/2505.06219) scores a candidate camera from the point cloud of the views taken so far,
without the candidate's image. Its authors have published no code or weights that we could find (2026-12-23), so this is
a reimplementation trained on our data. Call it that in any table.

**Result (2026-12-24), three seeds:** test K/L Spearman .393, regret .259 dB; validation I/J .364, .279 dB. `hl_reg_wide` has .665 and
.149 dB on test. The full comparison is in [baselines.md](../fastgs_ijkl_split/baselines.md).

**Open:** 60 epochs, the paper's number, look too few on our data. Validation Spearman still rose from about .25 (epoch 20) to
.37 (epoch 50) without overfitting, and only levelled off as the cosine schedule took the learning rate to zero. A 200-epoch run is
prepared (`VIN_EPOCHS=200`, about 32 s per epoch, 5.3 h for three seeds). The schedule is chosen by validation loss on I/J.

## What it does

1. `depth.py`: DA3 depth of the context views, back-projected and fused into one point cloud per context.
2. `model.py`: the cloud is projected into the candidate camera (512x512: normal, view count, depth). Local variance and
   the features are pooled to 256x256 and encoded by a 4-layer CNN. The fractions of empty pixels inside and outside
   the convex hull of the projection and the number of base views are added, and a 3-layer MLP with a CORAL output
   predicts one of 15 ordered classes. Candidates are ranked by the expected class.
3. `train.py`: three seeds (77-79), 60 epochs, AdamW, learning rate 1e-3, cosine annealing.

## Where it departs from the paper

| Point | Paper | Here | Reason |
| --- | --- | --- | --- |
| Target | relative Chamfer distance improvement | signed 14-view PSNR gain in dB | The comparison asks who predicts rendering gain best |
| Depth | ground truth in the experiments, estimated depth allowed | DA3, known cameras | Same inputs as our model |
| Label clipping | tanh of the z-scores | none | Monotone, so equal-frequency classes do not change |
| Augmentation | none stated | candidate camera jittered by up to half a lattice radius | Our standard regularization |
| Candidates <= 0 dB | not applicable | left out of the fit, ranked in the evaluation | As for `hl_reg_wide` |
| Kept epoch | not stated | lowest validation CORAL loss | Validation is I/J, test is scored once |

As in the paper, labels are z-scored per number of base views and cut into classes with equal counts (training split only).

The paper does not specify these, so they are our choices: normals from depth differences and in the candidate frame;
depth divided by the camera distance; view count from depth agreement within 2 %; voxel size 1/192 of the object
diameter; discs of two pixels radius; 3x3 variance windows; average pooling; a convex hull from 64 half planes;
3x3 convolutions with stride 2, group normalization and global average pooling; batches of four objects.

## Running it

Workstation (about 15 s), then copy the 6 MB file to the cluster:

```bash
python experiments/vin_nbv/inputs.py
rsync -avP data/fastgs-ijkl-full/vin-inputs.pt pr26nl00@student-login.vc.cit.tum.de:/scratch/vc15/pr26nl00/fastgs-ijkl/
```

Cluster, from `Reconstruction-Gain-Predictor/`:

```bash
bash experiments/vin_nbv/vin_nbv.sbatch --test   # login node, no GPU
sbatch experiments/vin_nbv/vin_nbv.sbatch        # resubmit to resume
```

The clouds take an estimated 3 to 5 GB (the job wants 8 GB free). An epoch takes 32 s on the RTX 5090. Training resumes after the last finished epoch.

Back on the workstation, the existing comparison picks the scores up as the row `vin_nbv`:

```bash
rsync -avP pr26nl00@student-login.vc.cit.tum.de:/scratch/vc15/pr26nl00/fastgs-ijkl/vin-nbv/run/vin-scores.pt data/fastgs-ijkl-full/
python experiments/fastgs_ijkl_split/baselines_table.py --output experiments/fastgs_ijkl_split/output/baselines-vin
```

The 200-epoch run writes to `vin-nbv/run-200/`. Save its scores as `vin-scores-200.pt` and pass them with `--vin-scores`.

Tests: `python experiments/vin_nbv/test_vin.py`.

## If it does badly

Check the training curves first (`log` in `seed<S>.pt`). Then ground-truth depth is the fair next step, since the paper's
own experiments use it. Do not tune on K/L.
