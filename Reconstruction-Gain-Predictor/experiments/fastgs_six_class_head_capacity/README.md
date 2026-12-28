# Reproduce the six-tier head comparison

Run from `Reconstruction-Gain-Predictor/` with the predictor dependencies,
TensorBoard, and Matplotlib installed. Use the following FastGS-all
inputs for matched runs.

- `data/fastgs-all/all-psnr.jsonl`
- `data/fastgs-all/views/`
- `data/fastgs-all/features.pt`

[Input and cache preparation](../../docs/feature_cache.md) covers the
manifest builder and LVSM extractor. The head runner reconstructs the
object split and gain cutoffs from those inputs. The split seed and
first fit seed are both 77. An optional `--reference` points to a locally
saved protocol whose recorded inputs, split, and calibration should be
verified during preparation.

The study compares the 32-unit baseline with wider or deeper heads.
Each uses seeds 77–79, 100 epochs, 128-action batches, 0.10 label
smoothing, and validation ranked probability score. The diagnostic
replays the baseline predictions, then the plotting command draws
per-tier top-1 and top-2 errors with 95% object-bootstrap intervals.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python experiments/fastgs_six_class_head_capacity/run.py \
  --output experiments/fastgs_six_class_head_capacity/results
python experiments/fastgs_six_class_head_capacity/diagnose_accuracy.py \
  experiments/fastgs_six_class_head_capacity/results
python experiments/fastgs_six_class_head_capacity/plot_class_errors.py
```

For separate PyTorch and Matplotlib environments, use `--replay-only`
then `--plot-only` on the plotting command. Charts and plotting CSVs are
written under `class_errors/`. Run the optional cutoff histogram with
`python -m experiments.fastgs_all_class_boundaries.plot_boundaries`.
