# Archived signed-gain regression

Run these commands from the predictor directory. They retain the former regression model and checkpoint formats for existing studies and runs.

```bash
python -m experiments.regressor.train --help
python -m experiments.regressor.baselines --help
python -m experiments.regressor.evaluate --checkpoint path/to/regression.pt
python -m experiments.regressor.predict --checkpoint path/to/regression.pt --input path/to/request.json --rank
python -m experiments.regressor.manifest_migration --upgrade path/to/legacy.jsonl
```

Dataset construction and LVSM extraction use the shared `dataset.py` and `lvsm_features.py` commands. The [34-object regression study](../cluster_34_heads/README.md) and [ordinal study](../cluster_34_ordinal/SUMMARY.md) document their own runners, split files, and results.
