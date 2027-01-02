# Results of the I/J/K/L split experiments

> **Old label rules, do not compare with current results.** Since 2027-01-02 the classes are 0 (redundant views only), 0–.25, .25–.5, .5–1, 1–2
> and > 2 dB, candidates with an average gain below 0 dB are dropped everywhere, and models of single test views ignore views below 0 dB
> ([rules](../../src/data/gain_rules.py), [current results](../../baselines/BASELINES.md)). Everything below was made before that, with other classes, with the
> candidates at or below 0 dB in the rankings, and with seeds 77–79. `hl_reg_wide` was retrained in [gain_rules](../gain_rules/README.md).

**Task.** Predict how much one candidate camera would improve a FastGS reconstruction, from the
context images and cameras only. The target is one of six PSNR-gain tiers. Setups and arm
definitions are in [METHODS.md](METHODS.md), commands in [README.md](README.md#reproduce-the-results).

**Best model of this folder.** `hl_reg_wide` (§7): test Spearman .665, regret .149 dB. [`per_view`](../per_view_gain/README.md) extends it with
the evaluation cameras and reaches .687 and .129 dB. Sections 1–5 use an earlier, incomplete version of the data, sections 6–9
the complete one. Their numbers are not comparable with each other.

**Class boundaries.** All comparisons use the **dynamic** tiers: zero plus the 20/40/60/80 %
quantiles of the positive training gains. The same comparisons with fixed boundaries (0, .5, 1, 1.5,
2 dB) are in the [appendix](#appendix-fixed-class-boundaries).

## Main findings of sections 1–5

1. **Image features matter most.** Adding DA3 tokens and coverage features to the camera poses
   raises test top-1 from 49.5 % to 60.4 %. Tuning the pose-only model does not close this gap.
2. **The choice of backbone matters little** once features are read out at the candidate's footprint.
   DA3, DINOv3 and LVSM-encoder tokens give 60.3–60.4 %, and all three together give 60.0 %.
3. **`ctx_pool_da3` has the best test top-1 (62.6 %) and Spearman (.643).** It encodes each context
   view by its content, relates the views to the candidate afterwards, and also receives the DA3
   features. On test it beats `pose_da3`, `pose_dino`, `pose_lvsmtok` and `pose_all` in top-1 and
   Spearman. On validation the Spearman lead over all four holds, but the top-1 lead over `pose_da3`
   and `pose_all` is not significant. It is not clearly better than `da3_xfer_attn`. By validation
   RPS it is tied for best with `ctx_attn_da3`.
4. **Attention between the context views has no consistent benefit.** It helps the DA3 model with a
   pretrained pose encoder, and it lowers regret when the views carry 4×4 grids. Neither
   variant beats `ctx_pool_da3` in top-1 or Spearman, and without grids attention does not help the
   context-first head.

## How to read the numbers

- **Data.** Validation is cohorts I/J, test is K/L. Sections 1–5: 191 objects with 5,725 actions and 183 with 5,445.
  Sections 6–9: 200 objects with 6,000 actions each. Values are means over seeds 77–79. Checkpoints are chosen by validation RPS.
- **Top-1, top-2.** Accuracy in percent over the six tiers.
- **RPS.** Ranked probability score of the predicted tier distribution. Lower is better.
- **Spearman.** Rank correlation of predicted and true gain among the candidates of one context.
- **Regret.** Gain lost by taking the top-ranked candidate instead of the best one, in dB. Lower is
  better.
- **Bold differences** have a 95 % interval that excludes zero (paired bootstrap over objects).
- **Retraining noise.** Refitting four arms with the same seeds moved the seed means by up to
  0.7 points top-1, .019 Spearman and .016 dB regret (largest change over both
  boundary schemes and both splits). The intervals do not include this, so treat smaller
  differences with caution even when they are bold.

## 1. Main comparison

| Arm | What it uses |
| --- | --- |
| `pose` | Context cameras relative to the candidate, no images |
| `lvsm` | LVSM decoder embedding for the candidate camera |
| `pose_hull` | Poses, visual hull and DA3 depth coverage |
| `pose_da3`, `pose_dino`, `pose_lvsmtok` | `pose_hull` plus that backbone's tokens, averaged over the candidate's footprint |
| `pose_all` | `pose_hull` plus the tokens of all three backbones |
| `da3_xfer_attn` | `pose_da3` with a pretrained, frozen pose encoder that has attention between views |
| `ctx_pool` | Context-first head: one token per view from DA3, DINOv3 and LVSM, candidate added afterwards |
| `ctx_pool_da3` | `ctx_pool` plus the `pose_da3` features |
| `ctx_attn_da3` | `ctx_pool_da3` plus attention between the views |

**Test (K/L)**

| Arm | Top-1 | Top-2 | RPS | Spearman | Regret (dB) |
| --- | --- | --- | --- | --- | --- |
| `pose` | 49.5 | 78.9 | .088 | .562 | .265 |
| `lvsm` | 56.8 | 84.4 | .073 | .512 | .276 |
| `pose_hull` | 53.4 | 81.7 | .080 | .586 | .219 |
| `pose_da3` | 60.4 | 87.3 | .066 | .609 | .185 |
| `pose_dino` | 60.3 | 86.7 | .065 | .598 | .182 |
| `pose_lvsmtok` | 60.3 | 87.2 | .065 | .614 | .197 |
| `pose_all` | 60.0 | 87.4 | .065 | .595 | .188 |
| `da3_xfer_attn` | 61.5 | 87.9 | .064 | .637 | .178 |
| `ctx_pool` | 60.6 | 87.7 | .064 | .592 | .218 |
| `ctx_pool_da3` | 62.6 | 88.3 | .061 | .643 | .173 |
| `ctx_attn_da3` | 61.6 | 88.1 | .062 | .629 | .177 |
| `ctx_attn_da3`, grid | 61.1 | 87.9 | .064 | .630 | .167 |

**Validation (I/J)**

| Arm | Top-1 | Top-2 | RPS | Spearman | Regret (dB) |
| --- | --- | --- | --- | --- | --- |
| `pose` | 51.6 | 78.3 | .090 | .540 | .294 |
| `lvsm` | 56.7 | 84.1 | .073 | .494 | .279 |
| `pose_hull` | 54.2 | 81.4 | .081 | .581 | .230 |
| `pose_da3` | 61.3 | 87.6 | .062 | .605 | .199 |
| `pose_dino` | 60.7 | 87.2 | .064 | .600 | .204 |
| `pose_lvsmtok` | 61.0 | 87.1 | .064 | .619 | .188 |
| `pose_all` | 61.4 | 88.0 | .061 | .608 | .207 |
| `da3_xfer_attn` | 62.0 | 88.5 | .061 | .631 | .181 |
| `ctx_pool` | 61.2 | 87.6 | .063 | .587 | .230 |
| `ctx_pool_da3` | 62.2 | 88.3 | .060 | .635 | .177 |
| `ctx_attn_da3` | 62.4 | 88.2 | .060 | .635 | .182 |
| `ctx_attn_da3`, grid | 61.8 | 87.9 | .062 | .622 | .173 |

## 2. `ctx_pool_da3` against the other arms

Each row is `ctx_pool_da3` minus the other arm. Positive is better for top-1 and Spearman, negative
is better for regret.

**Test (K/L)**

| Compared with | Top-1 (points) | Spearman | Regret (dB) |
| --- | --- | --- | --- |
| `pose` | **+13.1 [+10.9, +15.4]** | **+.081 [+.060, +.102]** | **−.092 [−.120, −.065]** |
| `lvsm` | **+5.9 [+4.4, +7.4]** | **+.131 [+.112, +.149]** | **−.103 [−.128, −.078]** |
| `pose_da3` | **+2.2 [+1.1, +3.4]** | **+.034 [+.023, +.046]** | −.012 [−.027, +.003] |
| `pose_dino` | **+2.4 [+1.3, +3.5]** | **+.045 [+.031, +.059]** | −.009 [−.029, +.011] |
| `pose_lvsmtok` | **+2.3 [+1.0, +3.6]** | **+.029 [+.016, +.043]** | **−.024 [−.040, −.008]** |
| `pose_all` | **+2.6 [+1.6, +3.6]** | **+.047 [+.035, +.061]** | **−.015 [−.031, −.000]** |
| `da3_xfer_attn` | **+1.2 [+0.1, +2.3]** | +.006 [−.005, +.018] | −.005 [−.020, +.009] |

**Validation (I/J)**

| Compared with | Top-1 (points) | Spearman | Regret (dB) |
| --- | --- | --- | --- |
| `pose` | **+10.7 [+8.7, +12.7]** | **+.095 [+.073, +.117]** | **−.116 [−.153, −.080]** |
| `lvsm` | **+5.5 [+4.1, +7.0]** | **+.141 [+.120, +.162]** | **−.102 [−.136, −.069]** |
| `pose_da3` | +0.9 [−0.1, +2.0] | **+.029 [+.018, +.040]** | **−.022 [−.040, −.002]** |
| `pose_dino` | **+1.6 [+0.4, +2.7]** | **+.035 [+.021, +.050]** | −.027 [−.053, +.001] |
| `pose_lvsmtok` | **+1.3 [+0.1, +2.5]** | **+.016 [+.003, +.029]** | −.011 [−.034, +.014] |
| `pose_all` | +0.8 [−0.1, +1.8] | **+.027 [+.015, +.038]** | **−.029 [−.047, −.012]** |
| `da3_xfer_attn` | +0.2 [−0.8, +1.3] | +.004 [−.007, +.015] | −.004 [−.022, +.016] |

- **Against `pose_da3`**, the Spearman gain holds on both splits. The top-1 gain is significant on
  test only, and the regret gain on validation only.
- **Against `da3_xfer_attn`**, only test top-1 differs significantly. The two are not clearly
  separated.
- **Without the DA3 features**, `ctx_pool` matches `pose_da3` in top-1, but its regret is about
  .03 dB worse on both splits. The candidate-specific DA3 features are still needed for choosing a
  view.
- **The cause of the gain is not isolated.** `ctx_pool_da3` differs from `pose_da3` in its inputs, its
  head and its training recipe. Its advantage over `pose_all`, which also uses all three backbones,
  suggests that extra backbones alone do not explain it.

## 3. Does attention between context views help?

Each row is the model with attention minus the same model without it.

| Attention added to | Top-1, test | Spearman, test | Regret, test | Top-1, val. | Spearman, val. | Regret, val. |
| --- | --- | --- | --- | --- | --- | --- |
| Pose tokens, 1 block: `pose` | −0.1 | +.006 | −.001 | −0.4 | −.002 | +.016 |
| Pose tokens, 1 block: `pose_da3` | **+0.7** | **+.009** | +.005 | −0.2 | +.004 | +.001 |
| Pose tokens, 1 block: `pose_dino` | −0.0 | +.004 | +.008 | **+1.0** | +.005 | +.005 |
| Pose tokens, 1 block: `pose_lvsmtok` | +0.1 | **+.012** | +.007 | −0.5 | −.001 | +.005 |
| Pose tokens, 2 blocks: `wide` | +0.3 | −.005 | +.005 | −0.1 | −.004 | **−.017** |
| Pose tokens, 2 blocks: `da3_xfer` | **+1.0** | **+.034** | −.010 | **+1.2** | **+.020** | −.014 |
| View content: `ctx_pool` | −0.2 | −.001 | +.005 | −0.0 | +.002 | −.002 |
| View content: `ctx_pool_da3` | **−1.0** | **−.013** | +.004 | +0.2 | +.000 | +.004 |
| View content, grid: `ctx_pool` | **+1.0** | +.007 | **−.019** | +0.0 | **+.010** | −.002 |
| View content, grid: `ctx_pool_da3` | −0.3 | **+.014** | **−.019** | +0.6 | +.006 | **−.017** |

- **On pose tokens**, `da3_xfer` gains top-1 and Spearman on both splits. The other effects are small
  or appear on one split only.
- **On view content without grids**, attention does not help. The test losses of `ctx_pool_da3` do
  not appear on validation.
- **On view content with grids**, attention added to `ctx_pool_da3` lowers regret by .017–.019 dB on
  both splits. This is only about as large as the retraining noise.
- **The head can learn relations.** On a synthetic duplicate-view task it reaches 99.8 % with
  attention and 71 % without. Either the relations add little for this label, or 3,982 contexts are
  too few to learn them. These experiments do not separate the two.

## 4. Do the 4×4 grids help?

| Comparison | Split | Top-1 (points) | Spearman | Regret (dB) |
| --- | --- | --- | --- | --- |
| `ctx_pool_da3`: grid − no grid | test | **−1.2 [−2.0, −0.3]** | **−.027 [−.038, −.016]** | +.013 [−.000, +.027] |
| `ctx_pool_da3`: grid − no grid | validation | **−1.0 [−2.0, −0.1]** | **−.019 [−.028, −.009]** | +.013 [−.001, +.026] |
| `ctx_attn_da3` with grid − `ctx_pool_da3` without | test | **−1.5 [−2.4, −0.6]** | **−.013 [−.024, −.003]** | −.006 [−.018, +.006] |
| `ctx_attn_da3` with grid − `ctx_pool_da3` without | validation | −0.4 [−1.3, +0.4] | **−.013 [−.022, −.004]** | −.004 [−.022, +.012] |

Not in this form. The grids lower the top-1 and Spearman of `ctx_pool_da3` on both splits. Adding
attention gives the lowest test regret of all arms (.167), but that lead over `ctx_pool_da3` without
grids is not significant, and Spearman stays lower on both splits. Overfitting of the larger view
tokens (633 instead of 201 dimensions) is a plausible cause, but it was not tested.

## 5. Pose-only tuning

The search covered 48 configurations. On test, the selected one gives 49.8 % top-1 against 49.5 % for
the default, and a Spearman of .561 against .562. Neither difference is significant.

## 6. Boundaries 0, .25, .5, 1 and 1.5 dB, class weighting and pose jitter

`ctx_pool_da3` on the **complete data** (42,000 actions), so these numbers are not comparable with the sections
above. Setup in [METHODS.md](METHODS.md), §13. Test K/L, means over seeds 77–79.

**Six classes, no jitter** (`output/balanced-tiers-20261220/`)

| Arm | Top-1 | Macro top-1 | Spearman | Regret (dB) |
| --- | --- | --- | --- | --- |
| plain | 64.6 | 51.9 | .639 | .180 |
| weighted loss | 63.9 | 55.5 | .637 | .171 |
| oversampling | 62.9 | 53.8 | .627 | .176 |
| both | 61.9 | 56.2 | .618 | .186 |

The macro gain of balancing comes almost entirely from the 32 test actions without any gain.

**Five classes, actions at or below 0 dB dropped** (`output/middle-tier-jitter-20261220/`)

| Arm | Pose jitter | Top-1 | Top-2 | Top-1, 1–1.5 dB | Top-1, .5–1 dB | Spearman | Regret (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| six-class plain model, same actions | – | 64.9 | 89.7 | 29.6 | 64.2 | .641 | .177 |
| plain | – | 64.9 | 89.6 | 29.4 | 65.3 | .629 | .176 |
| weight 1 | half radius | 65.2 | 89.6 | 26.2 | 66.2 | .634 | .173 |
| weight 1.5 | half radius | 64.4 | 89.5 | 43.6 | 59.5 | .632 | .173 |
| weight 2 | half radius | 63.4 | 89.4 | 51.3 | 55.1 | .631 | .172 |
| weight 3 | half radius | 62.0 | 88.9 | 60.9 | 47.6 | .624 | .174 |

- **Weighting the 1–1.5 dB class moves errors to its neighbours.** Weights 2 and 3 lower top-1 significantly on both
  splits. Weight 1.5 does so against weight 1 (−.7 and −.8 points) and raises macro top-1 by about 1 point.
- **The pose jitter has no consistent effect here.** Top-1 does not change significantly. Spearman gains .005 on test, not on validation.
  The full radius behaves the same. Overfitting is not reduced: validation RPS rises after epoch 10 as before.
- **Dropping the actions at or below 0 dB** leaves top-1 unchanged, but Spearman is lower than for the six-class
  model on both splits (−.007 and −.011).

## 7. Stronger regularization and HL-Gauss

Same setup as the five-class table of §6. The control is its "weight 1, half radius" arm (dropout .2, no noise).
Test K/L, means over seeds 77–79 (`output/regularize-hlgauss-20261220/`, 100 epochs).

| Arm | Best epoch | Top-1 | Top-2 | Spearman | Regret (dB) | Mean abs. error (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| control | 9 | 65.2 | 89.6 | .634 | .173 | .296 |
| dropout .4 | 39 | 65.3 | 90.0 | .643 | .170 | .295 |
| dropout .6 | 85 | 65.5 | 90.0 | .641 | .172 | .300 |
| noise .5 | 14 | 65.1 | 89.7 | .637 | .178 | .297 |
| noise 1 | 18 | 64.8 | 89.2 | .637 | .171 | .298 |
| dropout .4, noise .5 | 58 | 65.8 | 90.2 | .651 | .174 | .293 |
| dropout .6, noise 1 | 89 | 64.9 | 89.8 | .643 | .172 | .300 |
| HL-Gauss | 15 | 64.0 | 89.6 | .650 | .160 | .266 |
| HL-Gauss, also trained on gains at or below 0 dB | 16 | 63.5 | 89.5 | .654 | .158 | .264 |

- **HL-Gauss improves Spearman on both splits** (validation +.020 and +.026, test +.016 and +.019) and regret on
  validation (−.039 dB for both). On test the regret gain (−.014, −.015) is borderline and no larger than the retraining noise.
  Top-1 is 1.2 to 1.7 points lower on test.
- **The gain is not caused by ranking with dB instead of the expected tier.** The control ranked by its expected dB
  is slightly worse than by tier, and HL-Gauss ranks equally well either way.
- **Dropout .4 with noise .5 improves Spearman on both splits** (+.026, +.017) without losing top-1. Regret improves on
  validation only (−.025).
- **Dropout stops the overfitting**: validation RPS no longer rises after epoch 10. The best RPS improves only slightly.
  Noise alone does not stop it.
- The HL-Gauss range ends at 3 dB, but 4.3 % of the training gains are larger. They are all treated as 3 dB.

### HL-Gauss combined with regularization, and a wider range (`output/hlgauss-combined-20261220/`)

"reg" is dropout .4 with noise .5. The wide range has bins up to 8.2 instead of 3 dB, all bins .1 dB wide.

| Arm | Top-1, val. | Spearman, val. | Regret, val. | Top-1, test | Top-2, test | Spearman, test | Regret, test | Abs. error, test (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control | 64.4 | .623 | .186 | 65.2 | 89.6 | .634 | .173 | .296 |
| reg | 64.3 | .649 | .161 | 65.8 | 90.2 | .651 | .174 | .293 |
| HL-Gauss | 63.8 | .642 | .147 | 64.0 | 89.6 | .650 | .160 | .266 |
| HL-Gauss, reg | 63.7 | .655 | .141 | 65.2 | 90.4 | .664 | .149 | .256 |
| HL-Gauss, wide | 63.4 | .634 | .154 | 64.4 | 89.8 | .639 | .157 | .256 |
| **HL-Gauss, reg, wide** | 63.6 | .659 | .137 | 64.9 | 90.4 | .665 | .149 | .248 |
| HL-Gauss, reg, wide, also gains at or below 0 dB | 63.7 | .664 | .149 | 65.1 | 90.5 | .666 | .151 | .249 |

- **All three arms with HL-Gauss and reg beat the control in Spearman (+.030 to +.041) and regret (−.022 to −.049 dB) on
  both splits**, without a significant change in top-1. Both effects are larger than the retraining noise.
- **The regularization adds to HL-Gauss**: Spearman improves over HL-Gauss alone on both splits. Regret does not change significantly.
- **The wide range does not change ranking or top-1 significantly** when regularized. It predicts gains above 3 dB
  more accurately (mean absolute error .87 instead of 1.32 dB on test). Without regularization it lowers Spearman.
- Averaging the three seeds of "HL-Gauss, reg, wide" gives 65.5 % top-1, Spearman .675 and regret .143 dB on test.

### HL-Gauss with oversampling and tier weights (`output/hlgauss-balance-20261221/`)

"bal" draws the training actions with oversampling (sampling power .5) and weights the per-action HL-Gauss loss by the
tier of its gain: 1.5 on 1–1.5 dB and 1.2 on .25–.5 dB. Both on top of "HL-Gauss, reg". Test, mean of three seeds.

| Arm | Top-1 | Macro top-1 | Spearman | Regret | .0–.25 | .25–.5 | .5–1 | 1–1.5 | > 1.5 dB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control | 65.2 | 61.8 | .634 | .173 | 74.2 | 56.6 | 66.2 | 26.2 | 85.9 |
| control, 1.5 on 1–1.5 dB | 64.4 | 62.8 | .632 | .173 | 74.3 | 56.9 | 59.5 | 43.6 | 79.5 |
| HL-Gauss, reg | 65.2 | 62.4 | .664 | .149 | 79.2 | 46.7 | 68.0 | 29.5 | 88.8 |
| HL-Gauss, reg, bal | 63.6 | 63.2 | .660 | .149 | 76.3 | 50.4 | 55.6 | 52.6 | 81.3 |
| HL-Gauss, reg, wide | 64.9 | 62.2 | .665 | .149 | 78.9 | 47.0 | 66.7 | 30.1 | 88.4 |
| HL-Gauss, reg, wide, bal | 63.2 | 62.8 | .662 | .149 | 78.8 | 47.0 | 54.9 | 51.6 | 81.8 |

- **Balancing keeps the ranking gains of HL-Gauss.** Spearman and regret do not change significantly against the unbalanced
  arms, and stay significantly better than both cross-entropy controls on both splits.
- **It trades top-1 for the 1–1.5 dB tier**: that tier rises from about 30 to 52 %, the .5–1 and > 1.5 dB tiers fall by
  11–12 and 7 points. Top-1 falls by 1.6–1.7 points on test (significant on both splits for the wide arm, on test for the
  other). Macro top-1 rises by .6–1.5 points, significant on validation only.
- The 1.2 factor on .25–.5 dB lifts that tier by at most 4 points.
- The balanced arms peak later (best epochs 37–90) than the unbalanced HL-Gauss arms.

## 8. Ranking loss within each context

Same setup as §7, built on "HL-Gauss, reg, wide" (`hl_reg_wide`). Setup in [METHODS.md](METHODS.md), §13. Means over seeds 77–79
(`output/rank-loss-20261221/`, 100 epochs). The "context batches" arm is the control: it uses the batches the ranking loss needs, without
the loss.

| Arm | Best epoch | Top-1, val. | Spearman, val. | Regret, val. | Top-1, test | Top-2, test | Spearman, test | Regret, test | Abs. error, test (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HL-Gauss, reg, wide | 66 | 63.6 | .659 | .137 | 64.9 | 90.4 | .665 | .149 | .248 |
| context batches | 38 | 64.0 | .651 | .131 | 64.7 | 90.2 | .654 | .150 | .249 |
| context batches, ranking loss weight 1 | 80 | 64.5 | .654 | .146 | 65.4 | 90.7 | .665 | .137 | .255 |
| context batches, ranking loss weight 3 | 85 | 63.5 | .637 | .133 | 64.7 | 89.8 | .643 | .130 | .405 |

Differences against "HL-Gauss, reg, wide":

| Arm | Regret, test | Regret, val. | Spearman, test | Spearman, val. |
| --- | --- | --- | --- | --- |
| weight 1 | **−.012 [−.024, −.000]** | +.008 [−.003, +.020] | +.000 [−.007, +.007] | −.004 [−.011, +.003] |
| weight 3 | **−.020 [−.033, −.007]** | −.005 [−.021, +.010] | **−.022 [−.032, −.012]** | **−.022 [−.030, −.013]** |
| context batches | +.001 [−.009, +.011] | −.006 [−.016, +.003] | **−.011 [−.017, −.005]** | **−.008 [−.013, −.002]** |

- **The ranking loss does not lower regret on both splits.** Both weights lower it on test, by .012 and .020 dB, but not on
  validation. Against the context-batch control, weight 1 is better on test (−.013) and worse on validation (+.015).
  All of these are within the retraining noise.
- **Weight 3 costs Spearman (−.022 on both splits) and the dB estimates**: the mean absolute error rises from .25 to .41 dB.
- **Context batches alone lower Spearman slightly on both splits** (−.011 and −.008) and leave regret unchanged.
- Checkpoints are still chosen by validation RPS, which the ranking loss makes worse (.076 for weight 3 against .071).
  A choice by validation regret was not tried.

## 9. FisherRF and a model that sees the candidate image

Is the remaining error due to the method or the task? Two references for "HL-Gauss, reg, wide" (`hl_reg_wide`), setup in
[METHODS.md](METHODS.md), §14 (`output/fisherrf-compare/`, `output/candidate-view/`). All other baselines are in
[BASELINES.md](../../baselines/BASELINES.md).

| Method | Top-1, val. | Spearman, val. | Regret, val. | Top-1, test | Spearman, test | Regret, test |
| --- | --- | --- | --- | --- | --- | --- |
| HL-Gauss, reg, wide | 63.6 | .659 | .137 | 64.9 | .665 | .149 |
| the same, also sees the candidate image | 63.4 | .657 | .142 | 64.3 | .663 | .150 |
| FisherRF | – | .301 | .332 | – | .315 | .288 |

| Difference | Spearman, test | Regret, test | Spearman, val. | Regret, val. |
| --- | --- | --- | --- | --- |
| with − without candidate image | −.002 [−.008, +.005] | +.001 [−.010, +.012] | −.002 [−.009, +.004] | +.005 [−.006, +.016] |
| HL-Gauss, reg, wide − FisherRF | **+.350 [+.318, +.381]** | **−.139 [−.167, −.113]** | **+.358 [+.330, +.386]** | **−.194 [−.229, −.161]** |

- **Seeing the candidate image does not help.** Spearman and regret are unchanged on both splits, and top-1 does not improve
  (test −0.6 [−1.3, +0.0]).
- **This is not an upper bound for the task.** The model gets the image only as 85 DINOv3 values (a pooled token, coarse foreground
  and similarities to the context). It shows that this summary adds nothing to the current inputs with this head and amount of data.
  Finer image detail or a comparison with a rendering of the reconstruction could still help.
- **Our model ranks far better than FisherRF**, although FisherRF uses the fitted reconstruction and ours does not.

## Limits

- **Many comparisons, no correction.** Some bold differences will be chance. Effects that appear on
  both validation and test are the ones to trust.
- **The test set has been looked at repeatedly** across these experiments. No configuration was
  chosen on it, but it is no longer untouched.
- **The context-first head is mostly untuned.** Its best epoch is typically 5–13 of 100. Stronger dropout and
  feature noise are tested in §7.

## Appendix: fixed class boundaries

The fixed tiers are different classes, so their top-1, top-2 and RPS **cannot be compared** with the
dynamic ones. Spearman and regret use the true gains and can be compared. In the backbone comparison
(`output/run-20261216/`), dynamic boundaries give a higher Spearman for every arm (+.045 to +.094 on
test). They do not lower regret significantly for any arm, and for some arms they raise it.

What changes with fixed boundaries:
- `ctx_pool_da3` no longer leads in top-1. All arms with backbone tokens lie within about one point
  of each other.
- `ctx_pool_da3` is better than `da3_xfer_attn` in test Spearman and regret, but not on validation.
- Attention lowers the Spearman of the pose-only models (`pose`, `wide`) on both splits, and
  `da3_xfer` no longer gains from it.

**Test (K/L)**

| Arm | Top-1 | Top-2 | RPS | Spearman | Regret (dB) |
| --- | --- | --- | --- | --- | --- |
| `pose` | 60.5 | 81.4 | .077 | .510 | .217 |
| `lvsm` | 66.8 | 86.8 | .060 | .441 | .261 |
| `pose_hull` | 62.9 | 83.8 | .069 | .541 | .197 |
| `pose_da3` | 69.5 | 89.3 | .053 | .524 | .173 |
| `pose_dino` | 70.1 | 89.6 | .051 | .519 | .186 |
| `pose_lvsmtok` | 69.9 | 89.0 | .052 | .546 | .183 |
| `pose_all` | 69.9 | 89.8 | .051 | .527 | .187 |
| `da3_xfer_attn` | 70.3 | 89.6 | .051 | .520 | .183 |
| `ctx_pool` | 69.4 | 89.0 | .053 | .527 | .201 |
| `ctx_pool_da3` | 70.4 | 90.2 | .050 | .558 | .169 |
| `ctx_attn_da3` | 70.1 | 89.4 | .051 | .552 | .172 |
| `ctx_attn_da3`, grid | 70.0 | 89.8 | .050 | .548 | .172 |

**Validation (I/J)**

| Arm | Top-1 | Top-2 | RPS | Spearman | Regret (dB) |
| --- | --- | --- | --- | --- | --- |
| `pose` | 60.3 | 80.8 | .080 | .496 | .230 |
| `lvsm` | 66.6 | 87.1 | .061 | .434 | .249 |
| `pose_hull` | 63.3 | 83.7 | .071 | .540 | .207 |
| `pose_da3` | 69.5 | 88.8 | .053 | .521 | .170 |
| `pose_dino` | 68.3 | 88.8 | .053 | .527 | .199 |
| `pose_lvsmtok` | 69.0 | 88.9 | .053 | .535 | .175 |
| `pose_all` | 69.7 | 89.2 | .052 | .530 | .181 |
| `da3_xfer_attn` | 69.9 | 89.1 | .052 | .540 | .168 |
| `ctx_pool` | 69.2 | 89.1 | .053 | .519 | .198 |
| `ctx_pool_da3` | 70.6 | 89.8 | .050 | .550 | .176 |
| `ctx_attn_da3` | 70.4 | 89.5 | .051 | .560 | .164 |
| `ctx_attn_da3`, grid | 69.5 | 89.2 | .052 | .545 | .172 |

**`ctx_pool_da3` against the other arms, test**

| Compared with | Top-1 (points) | Spearman | Regret (dB) |
| --- | --- | --- | --- |
| `pose` | **+9.9 [+7.8, +12.0]** | **+.047 [+.022, +.073]** | **−.048 [−.074, −.022]** |
| `lvsm` | **+3.6 [+2.1, +5.0]** | **+.116 [+.091, +.142]** | **−.091 [−.115, −.068]** |
| `pose_da3` | +0.9 [−0.1, +1.9] | **+.034 [+.019, +.049]** | −.003 [−.016, +.009] |
| `pose_dino` | +0.3 [−0.8, +1.3] | **+.039 [+.021, +.058]** | −.016 [−.035, +.003] |
| `pose_lvsmtok` | +0.6 [−0.7, +1.8] | +.012 [−.006, +.029] | −.013 [−.028, +.002] |
| `pose_all` | +0.5 [−0.4, +1.5] | **+.031 [+.015, +.046]** | **−.017 [−.033, −.003]** |
| `da3_xfer_attn` | +0.2 [−0.9, +1.2] | **+.038 [+.020, +.056]** | **−.013 [−.026, −.001]** |

**Attention between context views**

| Attention added to | Top-1, test | Spearman, test | Regret, test | Top-1, val. | Spearman, val. | Regret, val. |
| --- | --- | --- | --- | --- | --- | --- |
| Pose tokens, 1 block: `pose` | +0.1 | **−.042** | +.004 | **+0.3** | **−.028** | −.002 |
| Pose tokens, 1 block: `pose_da3` | +0.0 | +.004 | −.004 | −0.1 | +.003 | **−.017** |
| Pose tokens, 1 block: `pose_dino` | +0.1 | **−.019** | −.002 | **+0.8** | +.012 | −.007 |
| Pose tokens, 1 block: `pose_lvsmtok` | −0.0 | +.010 | −.001 | **+0.9** | +.005 | −.015 |
| Pose tokens, 2 blocks: `wide` | +0.1 | **−.006** | +.000 | −0.0 | **−.008** | +.000 |
| Pose tokens, 2 blocks: `da3_xfer` | +0.6 | **−.029** | +.007 | +0.1 | −.009 | −.006 |
| View content: `ctx_pool` | **−0.8** | +.005 | +.011 | −0.2 | +.010 | −.000 |
| View content: `ctx_pool_da3` | −0.3 | −.006 | +.002 | −0.2 | +.009 | **−.012** |
| View content, grid: `ctx_pool` | −0.0 | −.002 | +.001 | +0.3 | −.004 | −.003 |
| View content, grid: `ctx_pool_da3` | −0.5 | **+.013** | **−.016** | +0.2 | **+.021** | **−.017** |

**4×4 grids**

| Comparison | Split | Top-1 (points) | Spearman | Regret (dB) |
| --- | --- | --- | --- | --- |
| `ctx_pool_da3`: grid − no grid | test | +0.1 [−0.6, +0.8] | **−.023 [−.035, −.011]** | **+.019 [+.009, +.029]** |
| `ctx_pool_da3`: grid − no grid | validation | **−1.3 [−2.1, −0.6]** | **−.026 [−.038, −.014]** | +.013 [−.002, +.028] |
| `ctx_attn_da3` with grid − `ctx_pool_da3` without | test | −0.4 [−1.3, +0.5] | −.010 [−.022, +.002] | +.002 [−.009, +.013] |
| `ctx_attn_da3` with grid − `ctx_pool_da3` without | validation | **−1.1 [−1.8, −0.3]** | −.005 [−.017, +.007] | −.004 [−.017, +.009] |

**Pose-only tuning, test.** The selected configuration gives 60.9 % top-1 against 60.5 % for the
default, and a significantly higher Spearman (.544 against .510, +.034 [+.025, +.043]).

## Sources

- Sections 1 and 3: `summary.csv` and `paired_deltas.csv` in each run folder under `output/`.
- Sections 2 and 4: `output/cross-run-deltas.csv`, written by `compare_runs.py`.
- Section 5: `output/pose-search-20261217/`.

- Sections 6–9: `summary.csv` and `paired_deltas.csv` in the output folder named in each section.

To recompute the comparisons across runs, from `Reconstruction-Gain-Predictor/`:

```bash
python experiments/fastgs_ijkl_split/compare_runs.py
```
