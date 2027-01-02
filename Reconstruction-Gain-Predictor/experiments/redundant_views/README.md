# Training with the redundant views

> **Old label rules, do not compare with current results.** Since 2027-01-02 the classes are 0 (redundant views only), 0–.25, .25–.5, .5–1, 1–2
> and > 2 dB, candidates with an average gain below 0 dB are dropped everywhere, and models of single test views ignore views below 0 dB
> ([rules](../../src/data/gain_rules.py), [current results](../../baselines/BASELINES.md)). Everything below was made before that, with other classes, with the
> candidates at or below 0 dB in the rankings, and with seeds 77–79. The idea is now part of the rules, with other class boundaries.

Our model `hl_reg_wide` (see [RESULTS.md](../fastgs_ijkl_split/RESULTS.md) §7) trained once more with the redundant views (two per
context, gain 0 dB) and six classes: ≤ 0, > 0–.25, > .25–.5, > .5–1, > 1–1.5 and > 1.5 dB. Every redundant view is in ≤ 0. **Trained 2026-12-27.**

| | Train | Validation (I/J) | Test (K/L) |
| --- | --- | --- | --- |
| Redundant views | 5,726 | 1,182 | 1,088 |
| Retrained candidates with a gain ≤ 0 | 197 | 40 | 32 |
| Retrained candidates with a gain > 0 | 29,803 | 5,960 | 5,968 |

## Result (`output/run/`, mean of three seeds)

Retrained candidates only (`real`, six classes); differences with 95 % object bootstrap intervals:

| | Top-1, val. | Spearman, val. | Regret, val. | Top-1, test | Spearman, test | Regret, test |
| --- | --- | --- | --- | --- | --- | --- |
| with redundant views | 63.1 | .652 | .151 | 65.1 | .660 | .149 |
| `hl_reg_wide` | 63.4 | .659 | .137 | 64.6 | .665 | .149 |
| difference | -0.3 [-0.8, +0.3] | -.007 [-.013, -.001] | +.014 [+.003, +.025] | +0.5 [-0.1, +1.1] | -.004 [-.011, +.002] | +.000 [-.011, +.012] |

- All 1,088 redundant test views are predicted as ≤ 0 by every seed. The model does not transfer this to real candidates: it
  puts about 1 of the 32 with a gain ≤ 0 into ≤ 0.
- Ranking of real candidates does not improve: unchanged on test, slightly worse on validation.
- With all twelve candidates, test top-1 is 70.5 % and Spearman .786. The increase comes from the easy redundant views.

## Run

Needs the manifest of `cluster/features_all.sbatch` on scratch and the `hlgauss` run of
[fastgs_ijkl_split](../fastgs_ijkl_split/README.md#reproduce-the-results) on the workstation.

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
