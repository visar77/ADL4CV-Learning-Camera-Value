# True RRI of our candidate views

RRI (relative reconstruction improvement) is the target of [VIN-NBV](https://arxiv.org/abs/2505.06219):
`(CD(base) - CD(base + candidate)) / CD(base)`, with the Chamfer distance CD to the true surface. This experiment asks how
well the *true* RRI picks views for rendering quality on K/L. If even that fails, no model trained on RRI can do well at it.

## Result (2026-12-25, test K/L)

195 of 200 objects, 5,850 candidates. Five objects are left out because their computed outline does not match the images: Mom
Asparagus (2000s), Pawgust Puppy, Smoothie, darkwing-duck, old street lantern. Each cell is Spearman / regret.

| Ranked by | PSNR gain (regret in dB) | RRI (regret in RRI) |
| --- | --- | --- |
| **`hl_reg_wide` (ours, trained on PSNR gain)** | **.662 / .151** | .332 / .250 |
| VIN-NBV (ours, 60 epochs, trained on PSNR gain) | .390 / .260 | .315 / .241 |
| Farthest camera | .410 / .347 | .431 / .108 |
| Unseen hull surface | .372 / .236 | .549 / .172 |
| True RRI, seen surface at zero | .273 / .348 | 1 / 0 |
| True RRI, point-to-point | .310 / .332 | .823 / .049 |
| Random | 0 / .491 | 0 / .383 |

- **The true RRI is a weak guide to rendering quality.** It beats random but is worse than our predictions (Spearman -.389
  [-.426, -.351], regret +.197 dB [.156, .240]) and than VIN-NBV trained on PSNR gain.
- **It prefers views from below.** With 2 to 6 base views its picks have a mean height of -.56 (camera direction, -1 is straight
  below), against +.06 (2-3 views) and -.17 (4-6 views) for the best view by PSNR gain. Both pick the same view in 25 % of contexts.
- **On RRI, our model and VIN-NBV do not differ measurably** (both trained on PSNR gain), and simple geometric scores beat both.

Limits: the true RRI is not an upper bound for models trained on it. The farthest camera follows the RRI only partly, yet ranks
PSNR gains better than the RRI does. So VIN-NBV trained on RRI still has to be measured. With 8 or more base views the
first version often has nothing left to improve (RRI = 0 for 13 % of all candidates); the point-to-point version has no such ties.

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

The K/L result above used an earlier version that compared all point pairs (almost 6 h). The KD-tree version needs scipy.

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
python experiments/rri_oracle/oracle.py --output experiments/rri_oracle/output/all
```

`oracle.py` ranks every method by the PSNR gain and by both versions of the RRI: Spearman, regret, paired bootstraps, and a split by
number of base views. Rows whose scores are missing are left out. Tests: `python experiments/rri_oracle/test_rri.py`.
