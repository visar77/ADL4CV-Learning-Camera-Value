# Extended FastGS-all data on a frozen held-out cohort split

Retrains the most promising earlier LVSM gain-tier heads on the ten-sweep
FastGS-all corpus (959 objects, 34,355 records) and measures what the extra
training objects add.

**Superseded.** This is the setup of 2026-12-13 with eight-view labels and G/H as test set. Later work uses the I/J and K/L split of
[fastgs_ijkl_split](../fastgs_ijkl_split/README.md). The folder stays because later scripts import the ranking metrics and bootstraps in
`study.py`. Its own runs need two local manifests, `data/fastgs-all/all-psnr.jsonl` and `all-psnr.jsonl.six-sweeps`, that no script
here builds. `cv_fusion.py` compares LVSM and pose inputs by cross-validation on the same data, and `cv_tokens.py` does it for
the DA3, DINOv3 and LVSM tokens on the same folds.

## Frozen split

| Partition | Objects | Actions | Rule |
| --- | ---: | ---: | --- |
| Test | 192 | 5,734 | All of cohorts G and H (`fastgs-new100-{g,h}-20261208`). No earlier experiment or variant choice used them. |
| Validation | 58 | 1,740 | Seed 20261213 sample of the six-sweep objects. All arms share it. |
| Train `old` | 523 | 15,607 | Remaining six-sweep objects (the data used before 2026-12-09). |
| Train `full` | 709 | 21,155 | `old` + cohorts E and F. |
| `curve25/50/75` | 177/354/532 | | Nested seed-77 subsets of `full` (main recipe only). |

`split.json` in the results folder lists every object. Keep the G/H test
cohorts out of all future development decisions. Fixed-dB tier labels do not
depend on the training set. Normalization, tier representatives and the
prior bias come from each arm's training objects.

## Recipes

Each recipe is fit with seeds 77–79 for 100 epochs, batch 128, smoothing 0.10,
dropout 0.20, AdamW lr 0.003 / wd 0.1, validation-RPS checkpointing, one CPU thread:
six fixed tiers (0, .5, 1, 1.5, 2 dB) with a 32-unit MLP (main), five fixed
tiers, focal γ = 5, 128→64 and 256→128 MLPs, and the camera-only relative-pose
set encoder. Non-learned ranking baselines are nearest-test-camera, most-novel
and uniform choice. Paired intervals resample the 192 test objects 10,000 times.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.fastgs_extended_data.study \
  --output experiments/fastgs_extended_data/results-<date>
```

Outputs: `split.json`, `protocol.json`, `validation_by_seed.csv`,
`test_by_seed.csv`, `test_summary.csv`, `paired_test_deltas.csv` and checkpoints
under `<recipe>/<arm>/`. `--score-only` rescores existing checkpoints.
