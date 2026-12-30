# True RRI of our candidate views

RRI (relative reconstruction improvement) is the target of [VIN-NBV](https://arxiv.org/abs/2505.06219):
`(CD(base) - CD(base + candidate)) / CD(base)`, with the Chamfer distance CD to the true surface. This experiment asks how
well the *true* RRI picks views for rendering quality on K/L. If even that fails, no model trained on RRI can do well at it.

## Result (2026-12-26, test K/L)

195 of 200 objects, 5,850 candidates. Each cell is Spearman / regret. RRI is the point-to-point version both models were trained on.
Best trained model per column in bold.

| Ranked by | Trained on | Rendering: PSNR gain (dB) | Geometry: RRI |
| --- | --- | --- | --- |
| Our model (`hl_reg_wide`) | PSNR gain | **.662 / .151** | .404 / .122 |
| Our model | RRI | .336 / .333 | **.764 / .025** |
| VIN-NBV (our reimplementation, DA3 depth) | PSNR gain | .435 / .252 | .343 / .114 |
| VIN-NBV (our reimplementation, exact depth) | RRI | .288 / .337 | **.757 / .025** |
| Unseen hull surface | - | .372 / .236 | .622 / .066 |
| Farthest camera | - | .410 / .347 | .448 / .031 |
| True RRI | - | .310 / .332 | 1 / 0 |
| Random | - | 0 / .491 | 0 / .206 |

- **The target decides what a model is good at.** Trained on the RRI, both models rank geometry well and rendering quality poorly,
  close to what the true RRI achieves.
- **For rendering quality our model beats VIN-NBV with either target.** Against VIN-NBV on the RRI: Spearman +.374 [.340, .409],
  regret -.186 dB [-.224, -.150]. Against VIN-NBV on PSNR gain: +.227 [.204, .251], -.101 dB [-.123, -.080].
- **On its own target we match VIN-NBV:** Spearman +.007 [-.021, .034], regret -.000 [-.006, .006], although VIN-NBV gets exact depth
  and our model does not. On the other RRI version, with seen surface at zero, VIN-NBV ranks slightly better (.671 against .630,
  difference -.041 [-.069, -.014]) with equal regret.
- **The true RRI prefers views from below.** With 2 to 6 base views its picks have a mean height of -.56 (-1 is straight below),
  against +.06 (2-3 views) and -.17 (4-6 views) for the best view by PSNR gain.

VIN-NBV on the RRI kept epochs 68, 51 and 59 of 200, our model 56, 40 and 51 of 60. 55 of 1,400 objects (5 in test: Mom Asparagus
(2000s), Pawgust Puppy, Smoothie, darkwing-duck, old street lantern) have a computed outline that does not match their images and are
used nowhere. The cause was not examined. Tables: `output/all/`.

## How the RRI is computed (`labels.py`)

1. Blender exports the triangles of each object's saved corpus scene (or rebuilds it from the GLB). Nothing is rendered.
2. The triangles are rasterized into the 100 corpus cameras: exact depth at every pixel centre.
3. The true surface is everything the 100 cameras see, one point per voxel (1/256 of the object). Hidden interiors do not
   count, since no capture can improve them.
4. The CD of a set of views is the mean distance from the true surface to what the views capture. The opposite direction is
   zero, because exact depth lies on the surface.

The paper does not specify its CD in detail, so two versions are saved. In `chamfer`, surface that a camera sees has distance
zero. In `chamfer_sampled`, plain point-to-point distances, the gaps between pixels count too. `oracle.py` reports both.

Check per object: the outline of the computed depth against the alpha of ten rendered images. Objects below an IoU of .95 are
left out for every method and listed.

## Training on the RRI

The same job writes the exact-depth clouds that VIN-NBV projects, as in the paper's own experiments. Both methods are then trained
on the point-to-point RRI (`chamfer_sampled`), the literal Chamfer distance, which has no ties:

- **VIN-NBV**: `vin_nbv/train.py --rri-labels`, exact depth. Candidates with an RRI of 0 stay in, unlike 0 dB candidates.
- **Our model**: `our_model.py`, the `hl_reg_wide` recipe unchanged. The RRI is z-scored per number of base views, as for VIN-NBV, and
  mapped to the distribution of the PSNR gains its loss is built for. The map keeps every ranking within a context.

VIN-NBV gets exact depth here and our model does not. Objects whose outline does not match (IoU below .95) are not used.

## Running it

The KD-tree in `geometry.py` needs scipy.

```bash
# Workstation, from Reconstruction-Gain-Predictor/ (needs vin-inputs.pt)
python experiments/rri_oracle/inputs.py
rsync -avP data/fastgs-ijkl-full/rri-inputs.json pr26nl00@student-login.vc.cit.tum.de:/scratch/vc15/pr26nl00/fastgs-ijkl/
# Cluster: labels and clouds of all 14 sweeps, then VIN-NBV on the RRI. Resubmit either to resume.
bash experiments/rri_oracle/rri_oracle.sbatch --test
sbatch experiments/rri_oracle/rri_oracle.sbatch
VIN_TARGET=rri VIN_EPOCHS=200 sbatch experiments/vin_nbv/vin_nbv.sbatch      # writes vin-nbv/run-200-rri-exact
# Workstation
B=pr26nl00@student-login.vc.cit.tum.de:/scratch/vc15/pr26nl00/fastgs-ijkl
rsync -avP $B/rri/rri-labels.pt data/fastgs-ijkl-full/
rsync -avP $B/vin-nbv/run-200-rri-exact/vin-scores.pt data/fastgs-ijkl-full/vin-scores-rri.pt
python experiments/rri_oracle/our_model.py                                   # about 5 to 10 minutes on the CPU
python experiments/rri_oracle/oracle.py --vin-scores data/fastgs-ijkl-full/vin-scores-200.pt --output experiments/rri_oracle/output/all
```

`oracle.py` ranks every method by the PSNR gain and by both versions of the RRI: Spearman, regret, paired bootstraps, and a split by
number of base views. Rows whose scores are missing are left out. Tests: `python experiments/rri_oracle/test_rri.py`.
