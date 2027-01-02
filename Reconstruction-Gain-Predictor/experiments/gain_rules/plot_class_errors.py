"""Test error per true class of hl_reg_wide and hl_reg_wide_da3 -> output/class_errors_<model>.{png,svg,csv}.

  python experiments/gain_rules/plot_class_errors.py      after fit_models.py fit
"""
import importlib.util
from pathlib import Path

import fit_models as fm  # sets the import paths

import numpy as np
import torch

import balanced_tiers as bt
import context_first as cf
from baselines.data import OUTPUT as SCORES
from baselines.ranking import write_csv
from src.data.gain_rules import CUTOFFS, SEEDS, classes

PLOT = Path(__file__).resolve().parents[1] / "fastgs_six_class_head_capacity/plot_class_errors.py"
NAMES = ["0 dB (redundant views)", "0–0.25 dB", "0.25–0.5 dB", "0.5–1 dB", "1–2 dB", "> 2 dB"]


def main():
    spec = importlib.util.spec_from_file_location("class_error_plot", PLOT)  # this file has the same name
    figure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figure)
    fm.load(fm.OUTPUT / "inputs.pt")
    rows = torch.tensor(fm.D["everything"]["test"])
    target = classes(fm.D["gains"][rows]).numpy()
    objects = np.array([fm.D["identity"][i].split("\x1f")[0] for i in rows])
    loss = fm.average_loss()
    for name in fm.AVERAGE:
        bt.select_views(name)
        model = cf.build(bt.MODEL, cf.STATE["views"].shape[-1], fm.D["extra"].shape[1], len(loss.centers)).eval()
        errors, top = [], []
        for seed in SEEDS:
            model.load_state_dict(torch.load(fm.OUTPUT / name / f"seed{seed}.pt", weights_only=True)["model"])
            with torch.inference_mode():
                p = torch.cat([cf.logits(model, part, fm.D["extra"]).softmax(-1) for part in rows.split(1024)])
            order = (p @ loss.tier_matrix(p.new_tensor(CUTOFFS))).argsort(dim=1, descending=True, stable=True)[:, :2].numpy()
            match = order == target[:, None]
            errors.append(np.column_stack((~match[:, 0], ~match.any(1))))
            top.append(order[:, 0])
        saved = torch.load(SCORES / name / "classes.pt", weights_only=True)["test"]["classes"].numpy()
        if not np.array_equal(np.stack(top), saved):
            raise ValueError(f"{name}: classes differ from classes.pt.")
        errors = np.mean(errors, 0)
        out = figure.summarize(target, objects, errors)
        write_csv(fm.OUTPUT / f"class_errors_{name}.csv", out)
        accuracy = 100 * (1 - errors.mean(0))
        figure.plot(out, fm.OUTPUT, len(set(objects)), SEEDS, dict(top1=accuracy[0], top2=accuracy[1]), NAMES,
                    [("Training loss", "HL-Gauss  ·  84 bins −0.2 to 8.2 dB  ·  σ = 0.12  ·  bins summed into the six classes"),
                     ("Regularization", "Dropout 0.4  ·  noise 0.5 SD on image features  ·  pose jitter ½ lattice radius")],
                    name, "FastGS test set (cohorts K/L), candidates below 0 dB dropped", filename=f"class_errors_{name}")
        print(name, [round(r["top1_accuracy_pct"], 1) for r in out])


if __name__ == "__main__":
    main()
