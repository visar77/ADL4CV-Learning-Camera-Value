# Training with the redundant views

Our best model (`hl_reg_wide`, see `../fastgs_ijkl_split/RESULTS.md` §7) trained once more with the redundant views (two per
context, gain 0 dB) and six classes: ≤ 0, > 0–.25, > .25–.5, > .5–1, > 1–1.5 and > 1.5 dB. Every redundant view is in ≤ 0. **Status: not trained yet**, the DA3
features of the redundant views are missing.

| | Train | Validation (I/J) | Test (K/L) |
| --- | --- | --- | --- |
| Redundant views | 5,726 | 1,182 | 1,088 |
| Retrained candidates with a gain ≤ 0 | 197 | 40 | 32 |
| Retrained candidates with a gain > 0 | 29,803 | 5,960 | 5,968 |

## Run

1. Cluster, from `Reconstruction-Gain-Predictor`: `sbatch experiments/redundant_views/redundant_views.sbatch`
2. Copy `/scratch/vc15/$USER/fastgs-ijkl/redundant-views/redundant-tokens.pt` to `data/fastgs-ijkl-full/` on the workstation.
3. Workstation: `python experiments/redundant_views/fit_redundant.py`. It first checks that the new extraction reproduces
   `tokens-v3.pt` on one retrained candidate per context, and at the end that the reference models reproduce their stored results.

## Arms

- `zero_split`: the HL-Gauss target stays on its side of 0 dB. With the usual target a gain of exactly 0 gives 47 % to
  ≤ 0 and 50 % to 0–.25 dB, so even a perfect model would not predict ≤ 0.
- References, saved checkpoints: `hl_reg_wide` and `hl_reg_wide_all` (also trained on the retrained gains ≤ 0).

## Reading the results

- A redundant view has exactly the pose of a context view, so it is easy to recognize. Accuracy and Spearman over all
  twelve candidates (`all12`) rise for that reason alone and cannot be compared with earlier tables.
- Whether the redundant views help is decided on the retrained candidates (`real`, and `real5` = the earlier evaluation).
- The 0 dB of a redundant view is a definition. No base was trained for the extra 3,000 steps without a new view.

Tests: `python experiments/redundant_views/test_redundant_views.py`
