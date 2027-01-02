# SSIM gain as the target, with six tiers

> **Old label rules, do not compare with current results.** Since 2027-01-02 the classes are 0 (redundant views only), 0–.25, .25–.5, .5–1, 1–2
> and > 2 dB, candidates with an average gain below 0 dB are dropped everywhere, and models of single test views ignore views below 0 dB
> ([rules](../../src/data/gain_rules.py), [current results](../../baselines/BASELINES.md)). Everything below was made before that, with other classes, with the
> candidates at or below 0 dB in the rankings, and with seeds 77–79. The PSNR boundaries do not apply to SSIM gains, and nothing here was retrained.

The two best models (`mean`: average gain; `views_poses`: 14 single gains, see `../per_view_gain/`) trained on the SSIM gain
(candidate - base) instead of the PSNR gain, and scored with several tier boundaries.

## Result (2026-12-27, test K/L, 200 objects, seeds 77-79, average over 14 views)

| Tiers | Boundaries (SSIM x 1000) | `views_poses`: top-1 / lowest-highest tier | `mean`: top-1 / lowest-highest tier |
| --- | --- | --- | --- |
| `dynamic` (usual rule, zero tier <= 0) | 0, 1.21, 2.69, 5.20, 11.01 | 75.0 % / 0-88 % | 74.2 % / 0-88 % |
| `sixths` | 0.99, 2.07, 3.72, 6.47, 12.87 | 69.1 % / 58-88 % | 68.7 % / 57-88 % |
| `doubling` | 1, 2, 4, 8, 16 | 69.3 % / 55-87 % | 68.9 % / 59-88 % |
| **`even`** (chosen on I/J) | 0.70, 1.83, 4.03, 8.02, 16.93 | **70.5 % / 66-88 %** | 69.9 % / 65-88 % |

Accuracy per tier with `even`, zero tier first: `views_poses` 69.5, 66.4, 68.2, 68.5, 68.9, 87.5; `mean` 69.7, 69.0, 67.1, 65.0, 68.2, 87.6.

- **A strict zero tier does not work.** Only 0.6 % of the training gains are <= 0 (19 of 6,000 on K/L) and none is recognized. In the
  other variants the zero tier means "practically no gain".
- **The two models do not differ reliably on the average.** `views_poses` minus `mean`: Spearman .748 / .742, +.006 [-.002, .013] on
  K/L (+.013 [.006, .019] on I/J). Top-1 differences are +.3 to +.8 points on K/L, none significant.
- **Single views need `views_poses`:** Spearman .654, `even` top-1 58.7 % (54-83 % per tier).
- **SSIM and PSNR ask for different views.** Spearman / regret on K/L:

| Model, trained on | Ranked by SSIM gain (regret x 1000) | Ranked by PSNR gain (regret dB) |
| --- | --- | --- |
| `views_poses`, SSIM | .748 / 0.71 | .592 / .185 |
| `mean`, SSIM | .742 / 0.76 | .583 / .186 |
| `views_poses`, PSNR | .683 / 1.16 | .687 / .129 |
| `mean`, PSNR | .674 / 1.26 | .669 / .141 |

- **Part of the higher tier accuracy comes from the context.** Giving all ten candidates their true context mean already reaches 69.1 % top-1
  with the `dynamic` tiers (PSNR: 61.8 %), see `context_check.py`. Spearman and regret, computed within a context, are not affected.
- **The bin scale hardly matters:** `mean_linear` (evenly spaced bins) minus `mean` is within the noise on both splits.

## Against the baselines (`baselines_ssim.py`)

Average SSIM gain, regret x 1000. The five learned heads (`pose*`, `lvsm`) are refitted on the SSIM gain with pose jitter; VIN-NBV is not (it
needs the cluster) and is the PSNR-trained run. Both our models beat every baseline on both metrics and splits, all intervals exclude zero.

| Method | Spearman, test | Regret, test | Spearman, I/J | Regret, I/J |
| --- | --- | --- | --- | --- |
| ours, 14 views | 0.748 | 0.71 | 0.764 | 0.67 |
| ours, average | 0.742 | 0.76 | 0.751 | 0.71 |
| pose_hull | 0.674 | 1.43 | 0.692 | 1.23 |
| pose | 0.584 | 1.55 | 0.583 | 1.62 |
| pose_texture | 0.593 | 1.64 | 0.589 | 1.74 |
| lvsm | 0.547 | 1.68 | 0.562 | 1.54 |
| pose_lvsm | 0.547 | 1.84 | 0.554 | 1.77 |
| novel_surface_fraction | 0.355 | 2.09 | 0.328 | 2.09 |
| vin_nbv (PSNR-trained) | 0.420 | 2.19 | 0.397 | 2.26 |
| fisherrf | 0.305 | 2.54 | 0.292 | 2.56 |
| random | 0.000 | 3.82 | 0.000 | 3.65 |
| nearest evaluation camera | 0.242 | 4.06 | 0.246 | 4.02 |
| farthest camera | 0.376 | 4.20 | 0.341 | 4.58 |
| novel_pixel_fraction | 0.181 | 4.81 | 0.146 | 5.10 |

The heads keep their simpler recipe (softmax over the dynamic tiers), so part of our lead may come from training rather than inputs.

## ListNet on the 14-view model (2026-12-27, `listnet.py`)

`views_poses` trained 20 more epochs from its saved checkpoints, with and without a ListNet loss over the ten candidates of a context. Last epoch
kept, no selection. Test K/L, seeds 77-79; "single views" ranks separately per test view. Regret x 1000.

| Arm | Average: Spearman / regret | Single views: Spearman / regret | Top-1, `even` |
| --- | --- | --- | --- |
| start (`views_poses`) | .748 / .71 | .654 / .86 | 70.5 % |
| control, no ranking loss | .753 / .66 | .658 / .84 | 69.3 % |
| ListNet on the average, weight 1 | .762 / .59 | .642 / .85 | 68.5 % |
| ListNet on the average, weight 3 | **.768** / .61 | .645 / .87 | 69.1 % |
| ListNet on each single view, weight 1 | .755 / .66 | **.659 / .80** | 66.8 % |

- **Ranking the average improves its Spearman on both splits.** Against the control: weight 1 +.009 [.004, .014] on K/L and +.009 [.005, .014] on
  I/J; weight 3 +.014 [.009, .020] and +.013 [.008, .019]. Regret is lower everywhere, but no interval excludes zero.
- **It costs single-view ranking** (-.013 to -.016 Spearman, both splits) and .2 to 1.8 points of tier accuracy (significant on I/J only).
- **Ranking single views only lowers single-view regret** (-.035 on K/L, -.053 on I/J), and costs 2.6 to 2.9 points of tier accuracy.
- Not tried: training from scratch, other temperatures, the PSNR target. `even` was tuned on the start model, which favours it in top-1.

## Setup

- Labels: `ssim_labels.py` -> `<data>/view-ssim-gains.pt`, from the same results files. PSNR read the same way equals `view-gains.pt`.
- Heads, inputs, regularization (with pose jitter), seeds and 100 epochs as in `../per_view_gain/train_views.py`. Differences: bins evenly spaced
  in asinh(gain / .001), checkpoints and learning rate by the error on that scale (I/J), and all 30,000 actions train, including gains <= 0.
- The boundaries enter neither the loss nor the checkpoint, so all variants share the same fits. A tier is the tier of the predicted gain.
- `even`: exact search for the boundaries with the highest minimum tier accuracy on I/J, over both models and all seeds, with at
  least 10 % of the training gains per tier. That limit is why the top tier stays easier than the rest.

## Limitations

- The width of the zero tier (.0007 to .001) is not backed by a measured repeat noise of SSIM.
- `even` was fitted to these models. Another model needs the same fixed boundaries, not new ones, for a comparison.
- `views_poses` again assumes known test cameras (see `../per_view_gain/README.md`).

## Run (workstation CPU, from this folder)

Run `view_labels.py` and `train_views.py` in `../per_view_gain/` first. `baselines_ssim.py` also needs `fisherrf-scores.jsonl` in
`data/fastgs-ijkl-full/` and `baselines/output/vin_nbv/scores.pt`, see [BASELINES.md](../../baselines/BASELINES.md#run-the-baselines).

```bash
python ssim_labels.py
python train_ssim.py --only views_poses 77 --threads 3   # one fit; 51 min with nine in parallel. Without --only: all, one thread each
python tiers.py            # under a minute, tables in output/tiers/
python context_check.py
python baselines_ssim.py   # about 5 min with the 15 refits, after tiers.py
python listnet.py          # about 28 min, twelve fits in parallel
```
