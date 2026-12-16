# Cohort split I/J (validation), K/L (test): all arms, fixed vs dynamic boundaries

Standing split from 2026-12-16: validation = cohorts I and J, test = cohorts K and L,
train = every other sweep (fastgs-100, fastgs-20-original-80-new, A–H). Labels are the PSNR
gain averaged over all 14 test views (8 cube corners + 6 face views, `metrics_14view`).
Every arm uses six classes and is fitted twice: with fixed cutoffs 0, .5, 1, 1.5 and 2 dB, and
with dynamic cutoffs (zero plus quantiles of the positive train gains, `GainTiers.fit`).

Run from `Reconstruction-Gain-Predictor/`.

## Data and plots

```bash
python experiments/fastgs_ijkl_split/build_data.py   # data/fastgs-ijkl/{view14,corner8}.jsonl, split.json
python experiments/fastgs_ijkl_split/plot_gains.py   # output/*.png|pdf, output/gain_summary.json
```

The inputs are the Hub downloads in `data/fastgs-all/hf/<sweep>/current`. Both manifests have the
same 39,799 actions on 1,333 objects. Train has 28,629 actions, validation 5,725 and test 5,445.

## Arms (`run.py`)

```bash
python experiments/fastgs_ijkl_split/run.py --output experiments/fastgs_ijkl_split/output/<run> \
  [--lvsm-features <features.pt for all sweeps>] [--tokens <tokens.pt for all sweeps>]
```

An arm runs only if its features cover every action; otherwise `protocol.json` lists it as
skipped. Arms: `pose`, `lvsm`, the DA3 token arms of `da3_geometry/cv_tokens.py` (`pose_hull`,
`pose_da3`, `da3`, `pose_texture`, `pose_da3_texture`) and the extra-backbone arms
(`pose_dino`, `pose_lvsmtok`, `pose_all`). Seeds are 77–79 with 32-unit heads, and each
checkpoint is chosen by validation RPS. PCA and standardization are fitted on train only.
Outputs are `summary.csv`, `by_seed.csv` and `paired_deltas.csv`. The deltas use a paired
object bootstrap: each arm dynamic vs fixed, and each arm against `pose`, `lvsm` and `pose_da3`.

Top-1 accuracy is not comparable between fixed and dynamic cutoffs, because the classes
differ. Within-context Spearman and selection regret use the true gains, so they are comparable.

## Feature extraction on the cluster

The workstation caches cover only part of the data. The LVSM cache covers the train sweeps.
The DA3 token cache has no G/H and no I–L. One job on the `da3` branch does all of it.
It needs no labels and resumes when resubmitted:

```bash
bash da3_geometry/prepare.sh /scratch/vc15/pr26nl00/da3-runtime-1.1 dinov3   # login node, once
sbatch da3_geometry/features_all.sbatch                                      # or DA3_EXTRAS=lvsm sbatch …
```

It writes to `/scratch/vc15/$USER/fastgs-ijkl/`:
- `all-psnr.jsonl` (`da3_geometry/all_sweeps_manifest.py`, built from the 14 scratch run folders)
- `lvsm512-bf16/features.pt`
- `da3-tokens/tokens.pt`

A local stand-in made of links to the Hub downloads produced a manifest containing every
fingerprint of `view14.jsonl`. Copy both `.pt` files back and rerun `run.py` with
`--lvsm-features` and `--tokens`. Finished pose fits are reused.
