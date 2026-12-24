# True RRI of our candidate views

RRI (relative reconstruction improvement) is the target of [VIN-NBV](https://arxiv.org/abs/2505.06219):
`(CD(base) - CD(base + candidate)) / CD(base)`, with the Chamfer distance CD to the true surface. This experiment asks how
well the *true* RRI picks views for rendering quality on K/L. If even that fails, no model trained on RRI can do well at it.

**Status (2026-12-24):** implemented and tested on the workstation. The cluster job has not run; there are no results.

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

## Running it

```bash
# Workstation, from Reconstruction-Gain-Predictor/ (needs vin-inputs.pt)
python experiments/rri_oracle/inputs.py
rsync -avP data/fastgs-ijkl-full/rri-inputs.json pr26nl00@student-login.vc.cit.tum.de:/scratch/vc15/pr26nl00/fastgs-ijkl/
# Cluster login node: unit tests, Blender and all input files
bash experiments/rri_oracle/rri_oracle.sbatch --test
sbatch experiments/rri_oracle/rri_oracle.sbatch      # RRI_LIMIT=5 for a trial; resubmit to resume
# Workstation
rsync -avP pr26nl00@student-login.vc.cit.tum.de:/scratch/vc15/pr26nl00/fastgs-ijkl/rri/rri-labels.pt data/fastgs-ijkl-full/
python experiments/rri_oracle/oracle.py --output experiments/rri_oracle/output/kl
```

`oracle.py` ranks each method on both targets (PSNR gain and RRI): Spearman, regret, paired bootstraps, and a split by number of
base views. Tests: `python experiments/rri_oracle/test_rri.py`.
