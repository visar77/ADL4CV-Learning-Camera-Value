# True RRI of our candidate views

> **Old label rules, do not compare with current results.** Since 2027-01-02 the classes are 0 (redundant views only), 0–.25, .25–.5, .5–1, 1–2
> and > 2 dB, candidates with an average gain below 0 dB are dropped everywhere, and models of single test views ignore views below 0 dB
> ([rules](../../src/data/gain_rules.py), [current results](../../baselines/BASELINES.md)). Everything below was made before that, with other classes, with the
> candidates at or below 0 dB in the rankings, and with seeds 77–79. Nothing here was retrained.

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

## Setup

- **RRI labels.** `baselines/rri/` computes the exact depth of the original 3-D models in the corpus cameras and the Chamfer distances from it. Objects whose
  computed outline does not match their images (IoU below .95) are left out for every method. Two versions are saved: in `chamfer`, surface
  that a camera sees has distance zero; `chamfer_sampled` has plain point-to-point distances, so the gaps between pixels count too.
- **VIN-NBV on the RRI** is the baseline `vin_nbv_rri`, with exact depth as in the paper. Candidates with an RRI of 0 stay in its training.
- **Our model on the RRI** (`our_model.py`) is the `hl_reg_wide` recipe unchanged, with 60 epochs. The RRI (`chamfer_sampled`) is z-scored per number of
  base views, as for VIN-NBV, and mapped to the distribution of the PSNR gains its loss is built for. The map keeps every ranking within a context.
- **`oracle.py`** ranks every method by the PSNR gain and by both versions of the RRI: Spearman, regret, paired bootstraps, and a split by number of base
  views. Rows whose scores are missing are left out.

[BASELINES.md](../../baselines/BASELINES.md) describes the labels, VIN-NBV and its training in more detail.

## Run

From `Reconstruction-Gain-Predictor/`, on the workstation. Needs from the [baselines](../../baselines/BASELINES.md#run-the-baselines) `vin-inputs.pt` and
`rri-labels.pt` in `data/fastgs-ijkl-full/` (copy the labels from `/scratch/vc15/$USER/fastgs-ijkl/rri/`) and the score files of `vin_nbv` and `vin_nbv_rri`,
and the `hlgauss` run of [fastgs_ijkl_split](../fastgs_ijkl_split/README.md#reproduce-the-results).

```bash
python experiments/rri_oracle/our_model.py                                   # about 5 to 10 minutes on the CPU
python experiments/rri_oracle/oracle.py --output experiments/rri_oracle/output/all
```
