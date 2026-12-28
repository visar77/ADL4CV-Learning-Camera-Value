# Reproduce the eleven-class LVSM head

Use the [FastGS-all inputs and environment](../fastgs_six_class_head_capacity/README.md).
The 32-unit LVSM head uses seeds 77–79 with the matched object split and
training recipe. Tier 0 covers nonpositive gains. Ten positive tiers use
rounded quantile ranks fitted on training actions only.

Run this command from `Reconstruction-Gain-Predictor/`.

```bash
python -m experiments.fastgs_eleven_class_errors.run
```

The experiment writes its protocol, checkpoints, per-tier tables, and
plots to its local `results/` directory. Use `--fit-only` followed by
`--plot-only` if PyTorch and Matplotlib are in separate environments.
