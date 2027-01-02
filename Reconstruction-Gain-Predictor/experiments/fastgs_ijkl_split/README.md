# Cohort split I/J (validation), K/L (test): all arms, dynamic (primary) and fixed boundaries

> **Old label rules, do not compare with current results.** Since 2027-01-02 the classes are 0 (redundant views only), 0–.25, .25–.5, .5–1, 1–2
> and > 2 dB, candidates with an average gain below 0 dB are dropped everywhere, and models of single test views ignore views below 0 dB
> ([rules](../../src/data/gain_rules.py), [current results](../../baselines/BASELINES.md)). Everything below was made before that, with other classes, with the
> candidates at or below 0 dB in the rankings, and with seeds 77–79. The split itself is unchanged. `hl_reg_wide` was retrained in [gain_rules](../gain_rules/README.md).

Standing split from 2026-12-16: validation = cohorts I and J, test = cohorts K and L,
train = every other sweep (fastgs-100, fastgs-20-original-80-new, A–H). Labels are the PSNR
gain averaged over all 14 test views (8 cube corners + 6 face views, `metrics_14view`).
Every arm uses six classes and is fitted twice: with dynamic cutoffs (zero plus quantiles of the
positive train gains, `GainTiers.fit`) and with fixed cutoffs 0, .5, 1, 1.5 and 2 dB. **Comparisons
are reported primarily with the dynamic cutoffs.** The fixed ones are secondary.

Run from `Reconstruction-Gain-Predictor/`.

The best model of this folder is `hl_reg_wide`. Its extension to single evaluation views, [`per_view`](../per_view_gain/README.md), ranks better when the
evaluation cameras are known. [METHODS.md](METHODS.md) describes every model, [RESULTS.md](RESULTS.md) has the results,
and [Reproduce the results](#reproduce-the-results) the commands. The baselines are in [baselines/](../../baselines/BASELINES.md).

## Data and plots

There are two versions of the data. Results on one are not comparable with results on the other, because the test objects and the
dynamic cutoffs differ.

| Folder | Content | Used for |
| --- | --- | --- |
| `data/fastgs-ijkl-full` | Complete data: 42,000 actions on 1,400 objects (train 30,000, validation 6,000, test 6,000) | RESULTS §6–9, patch attention, learning curve, baselines, all later experiments |
| `data/fastgs-ijkl` | State of 2026-12-16, before the reconstruction jobs had finished: 39,799 actions on 1,333 objects (28,629 / 5,725 / 5,445) | RESULTS §1–5 and appendix, results of `run-20261216` below |

The labels of the earlier actions did not change. The version depends on the revision of the Hub downloads that `current` points to:
`9ef092f9ae42c37234bf36be7ca0cab8e8b52a94` for the complete data, `33a96ecbc2ce88c5de30eb59206c7542d174ebeb` for the earlier state.
For the earlier state, pull every sweep with `--revision 33a96ecbc2ce88c5de30eb59206c7542d174ebeb`, run `build_data.py` (it writes to
`data/fastgs-ijkl` by default), and then pull the complete revision again. `pull` keeps the revisions side by side and moves `current`.

```bash
export FASTGS_IJKL_DATA=$PWD/data/fastgs-ijkl-full
python experiments/fastgs_ijkl_split/build_data.py --output $FASTGS_IJKL_DATA   # view14.jsonl, corner8.jsonl, split.json
python experiments/fastgs_ijkl_split/plot_gains.py                               # output/*.png|pdf, output/gain_summary.json
```

`python -m baselines.build_data` writes the same `view14.jsonl` and `split.json`. Only the plots need `corner8.jsonl`.

The inputs are the Hub downloads in `data/fastgs-all/hf/<sweep>/current`, see
[Run the baselines](../../baselines/BASELINES.md#run-the-baselines) for the download command. `FASTGS_IJKL_DATA` selects the data folder. Without
it, `run.py`, `context_first.py`, `search_pose.py`, `attention_study.py` and `patch_attention.py` use `data/fastgs-ijkl`, and
`balanced_tiers.py` and everything built on it use `data/fastgs-ijkl-full`.

## Arms (`run.py`)

```bash
python experiments/fastgs_ijkl_split/run.py --output experiments/fastgs_ijkl_split/output/<run> \
  [--lvsm-features <features.pt for all sweeps>] [--tokens <tokens.pt for all sweeps>]
```

An arm runs only if its features cover every action; otherwise `protocol.json` lists it as
skipped. Arms: `pose`, `lvsm`, the DA3 token arms (`pose_hull`,
`pose_da3`, `da3`, `pose_texture`, `pose_da3_texture`) and the extra-backbone arms
(`pose_dino`, `pose_lvsmtok`, `pose_all`). Seeds are 77–79 with 32-unit heads, and each
checkpoint is chosen by validation RPS. PCA and standardization are fitted on train only.
Outputs are `summary.csv`, `by_seed.csv` and `paired_deltas.csv`. The deltas use a paired
object bootstrap: each arm dynamic vs fixed, and each arm against `pose`, `lvsm` and `pose_da3`.

**Pose jitter is on by default** in every training script here since 2026-12-20 (`src/data/pose_jitter.py`, half the
lattice radius, `--pose-jitter 0` switches it off). Details are in [METHODS.md](METHODS.md), §0. The results in this file
were trained without it, so refit a reference before comparing a new run with it.

Top-1 accuracy is not comparable between fixed and dynamic cutoffs, because the classes
differ. Within-context Spearman and selection regret use the true gains, so they are comparable.

## Readable report (`report.py`)

```bash
python experiments/fastgs_ijkl_split/report.py --run experiments/fastgs_ijkl_split/output/<run>
```

It replays every checkpoint on test K/L and checks the replay against `summary.csv`. It writes
`overview.md`, which has the test and validation tables and the paired comparisons with ✓/✗
marks, and `class_errors/<arm>-<scheme>.png` (with CSVs). Those are the top-1/top-2 error per
true tier, drawn with `plot` from `fastgs_six_class_head_capacity/plot_class_errors.py`.

## Feature extraction on the cluster

One job extracts the features of all sweeps, `sbatch cluster/features_all.sbatch`. Setup, outputs and where to copy them are in
[feature_extraction.md](../../docs/feature_extraction.md). It writes `lvsm-features.pt` and `tokens-v3.pt`.

## Reproduce the results

Run on the workstation CPU after `build_data.py` and the feature extraction. Later runs read the checkpoints of earlier ones, so keep the order
and the folder names. Finished fits are reused when a command is repeated.

```bash
export FASTGS_IJKL_DATA=$PWD/data/fastgs-ijkl-full
R=experiments/fastgs_ijkl_split; O=$R/output
F=(--lvsm-features $FASTGS_IJKL_DATA/lvsm-features.pt --tokens $FASTGS_IJKL_DATA/tokens-v3.pt)

# References on the complete data, without pose jitter as in the reported runs
python $R/run.py --output $O/run-full "${F[@]}" --pose-jitter 0
python $R/context_first.py --output $O/context-first-full "${F[@]}" --pose-jitter 0

# RESULTS §6: six classes, then five classes with pose jitter
python $R/balanced_tiers.py --experiment balance --output $O/balanced-tiers-20261220
python $R/balanced_tiers.py --experiment middle --output $O/middle-tier-jitter-20261220
# RESULTS §7: hl_reg_wide is in the second run
python $R/balanced_tiers.py --experiment regularize --epochs 100 --output $O/regularize-hlgauss-20261220
python $R/balanced_tiers.py --experiment hlgauss --epochs 100 --output $O/hlgauss-combined-20261220
python $R/save_scores.py                                   # scores.pt of hl_reg_wide, for python -m baselines.evaluate
python $R/balanced_tiers.py --experiment hlbalance --epochs 100 --output $O/hlgauss-balance-20261221
# RESULTS §8
python $R/balanced_tiers.py --experiment rank --epochs 100 --output $O/rank-loss-20261221
# RESULTS §9: needs fisherrf-scores.jsonl of the baselines, and candidate-dinov3.pt of candidate_dinov3.sbatch (cluster)
python $R/fisherrf_compare.py --output $O/fisherrf-compare
python $R/balanced_tiers.py --experiment candview --epochs 100 --output $O/candidate-view
# hl_reg_wide with DA3 as its only backbone (not in RESULTS.md)
python $R/balanced_tiers.py --experiment backbone --epochs 100 --output $O/backbone-da3-20270102
```

`balanced_tiers.py` takes 60 epochs without `--epochs`. `--experiment attention` (`ctx_attn_da3` with the same training) is implemented, but its
results are not part of RESULTS.md.

RESULTS §1–5 and the appendix use the earlier data:

```bash
export FASTGS_IJKL_DATA=$PWD/data/fastgs-ijkl
F=(--lvsm-features $FASTGS_IJKL_DATA/lvsm-features.pt --tokens $FASTGS_IJKL_DATA/tokens-v3.pt)
python $R/run.py --output $O/run-20261216 "${F[@]}" --pose-jitter 0
python $R/search_pose.py --output $O/pose-search-20261217 --pose-jitter 0
python $R/run.py --output $O/attn-20261217 "${F[@]}" --pose-jitter 0 \
  --arms pose,pose_attn,pose_da3,pose_da3_attn,pose_dino,pose_dino_attn,pose_lvsmtok,pose_lvsmtok_attn
python $R/attention_study.py --output $O/attn-study-20261217 "${F[@]}" --pose-jitter 0
python $R/context_first.py --output $O/context-first-20261218 "${F[@]}" --pose-jitter 0
python $R/context_first.py --output $O/context-first-grid-20261218 "${F[@]}" --pose-jitter 0 --grid
python $R/compare_runs.py                                                  # comparisons across these runs
```

## Results (`output/run-20261216/`, 2026-12-16)

Features: `data/fastgs-ijkl/lvsm-features.pt` and `tokens.pt` (DA3-LARGE-1.1 with DINOv3 and LVSM
tokens, all 39,799 actions). `tokens-v3.pt` holds the same merged features. Means over seeds 77–79.

| Test K/L, dynamic cutoffs | Top-1 | Top-2 | Spearman | Regret (dB) |
| --- | --- | --- | --- | --- |
| pose | 49.5 | 78.9 | .562 | .265 |
| lvsm | 56.8 | 84.4 | .512 | .276 |
| pose_hull | 53.4 | 81.7 | .586 | .219 |
| pose_texture | 55.6 | 83.6 | .574 | .244 |
| da3 (no pose encoder) | 59.5 | 86.6 | .567 | .194 |
| **pose_da3** | 60.4 | 87.3 | .609 | .185 |
| pose_da3_texture | 61.0 | 87.4 | .614 | .186 |
| pose_dino | 60.3 | 86.7 | .598 | .182 |
| pose_lvsmtok | 60.3 | 87.2 | .614 | .197 |
| pose_all | 60.0 | 87.4 | .595 | .188 |

Paired object bootstrap on the test set, dynamic cutoffs:
- **pose_da3 − pose:** top-1 +10.9 points [8.7, 13.1], Spearman +.047 [.025, .069],
  regret −.080 dB [−.108, −.054].
- **pose_da3 − lvsm:** top-1 +3.6 [2.1, 5.2], Spearman +.096 [.076, .116],
  regret −.091 dB [−.116, −.066].
- `pose_dino`, `pose_lvsmtok` and `pose_da3_texture` do not differ significantly from `pose_da3` on test.
  `pose_all` has a slightly lower Spearman (−.013 [−.024, −.002]).

**Dynamic vs fixed cutoffs.** Dynamic cutoffs raise within-context Spearman for every arm
(test +.045 to +.094, all intervals above zero). They do not lower regret significantly for any arm.
On test, regret is significantly worse for pose, pose_hull and pose_texture.

The later experiments and the main results with fixed cutoffs are in [RESULTS.md](RESULTS.md).
Every arm with both schemes is in the run's `summary.csv`.

The training-free hull scores are weak: novel-surface Spearman is .37 and its regret .230 dB.
DA3 forward on the RTX 5090 takes 0.06 s with 2 base views and 0.47 s with 14. Readout takes
15 ms per candidate on the CPU.

## Cross-attention on all DA3 patch tokens (`patch_attention.py`)

A candidate camera token attends directly to every foreground patch token of the context
(`PatchAttentionHead`), instead of the fixed depth projection of `pose_da3` or the one pooled token
per view of `context_first.py`. DA3 still runs once per context over all of its posed views.
Tokens are layers 15 and 23, PCA 128 each. Each patch also carries its camera ray in the candidate frame.

| Arm | Inputs |
| --- | --- |
| `patch_rays` | Control: the patch rays without token content |
| `patch_xattn` | Rays and DA3 patch tokens |
| `patch_xattn_da3` | `patch_xattn` plus the `pose_da3` candidate features |

```bash
export FASTGS_IJKL_DATA=$PWD/data/fastgs-ijkl-full R=experiments/fastgs_ijkl_split
# 1. workstation: labels, cameras, split -> patch-inputs.pt (39 MB), then copy it to /scratch/vc15/$USER/fastgs-ijkl/
python $R/patch_attention.py inputs
# 2. cluster, after features_all.sbatch (resumes when resubmitted). The arms are fitted on the cluster.
sbatch experiments/fastgs_ijkl_split/patch_attention.sbatch
# 3. workstation: copy patch-attention-full/ to $R/output/, then score against run-full and context-first-full
python $R/patch_attention.py score --run $R/output/patch-attention-full \
  --base-run $R/output/run-full --context-run $R/output/context-first-full
python $R/grid_attention.py --run $R/output/grid-attention-full --pose-jitter 0 \
  --base-run $R/output/run-full --context-run $R/output/context-first-full
python $R/learning_curve.py --output $R/output/learning-curve-full --context-run $R/output/context-first-full
```

The results below were fitted without pose jitter. The cluster job now uses the default jitter. Add `--pose-jitter 0` to the `fit` command in
`patch_attention.sbatch` to repeat them.

`grid_attention.py` is a coarse CPU version that attends to the cached 4x4 grids of DA3, DINOv3 and LVSM.

About 4.6 million foreground patches (2.3 GB in half precision) are expected. `score` also compares
every arm with `pose`, `pose_da3`, `ctx_pool` and `ctx_pool_da3` from the earlier runs.

### Results on the complete data (2026-12-20)

Test K/L, dynamic cutoffs, means over seeds 77-79. Runs in `output/`: `patch-attention-full`, `grid-attention-full`,
`run-full`, `context-first-full`; paired tests between them in `patch-vs-grid-full`.

| Arm | Top-1 | Spearman | Regret (dB) |
| --- | --- | --- | --- |
| pose | 50.1 | .554 | .262 |
| patch_rays (control) | 52.1 | .582 | .266 |
| grid_dinov3 (4x4) | 58.6 | .548 | .253 |
| grid_lvsm (4x4) | 58.9 | .577 | .236 |
| grid_da3 (4x4) | 59.4 | .609 | .212 |
| pose_da3 | 61.2 | .612 | .195 |
| patch_xattn | 61.7 | .618 | .190 |
| ctx_pool_da3 | 61.7 | .632 | .187 |
| ctx_attn_da3 | 62.2 | .639 | .171 |
| patch_xattn_da3 | 62.5 | .629 | .169 |

- `patch_xattn` does not differ significantly from `pose_da3`; `patch_xattn_da3` beats `pose_da3` on all three metrics.
- `patch_xattn_da3` and `ctx_attn_da3` do not differ significantly on any metric, with either scheme.
- `patch_xattn` - `grid_da3`: top-1 +2.3 points [1.2, 3.4], regret -.022 dB [-.039, -.005], Spearman +.009 [-.003, .020].
  This is not resolution alone: the patch arm also uses layer 15 and 256 instead of 128 token dimensions.

## Learning curve (`learning_curve.py`, `output/learning-curve-full`, 2026-12-20)

`ctx_attn_da3` on nested, sweep-balanced subsets of the training objects (a different draw per seed), with equal
optimizer steps and unchanged class boundaries, validation and test sets. Test K/L, dynamic cutoffs, seeds 77-79:

| Training objects | Top-1 | Spearman | Regret (dB) |
| --- | --- | --- | --- |
| 125 | 55.9 | .562 | .211 |
| 250 | 58.4 | .601 | .190 |
| 500 | 59.4 | .617 | .175 |
| 1,000 | 62.2 | .639 | .171 |

500 to 1,000 objects: top-1 +2.8 points [1.9, 3.7], Spearman +.022 [.012, .033], regret -.004 dB [-.017, .010].
On validation the regret gain is significant (-.017 [-.033, -.001]). Top-1 and Spearman have not levelled off.
Caveat: small subsets peak at the first validation checks, so their checkpoints are chosen more coarsely.
