# Reproduce the five-tier LVSM middle split

Use the [FastGS-all inputs and environment](../fastgs_six_class_head_capacity/README.md).
Keep the original nonpositive, lowest positive, and highest gain ranges.
Repartition the combined range of original tiers 2–4 at its training-set
median. The three 32-unit LVSM heads use the matched object split and
seeds 77–79.

Run this command from `Reconstruction-Gain-Predictor/`.

```bash
python -m experiments.fastgs_five_class_middle_split.run
```

The experiment writes its protocol, checkpoints, per-tier tables, and
plots to its local `results/` directory. Use `--fit-only` followed by
`--plot-only` if PyTorch and Matplotlib are in separate environments.
