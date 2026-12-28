"""Refit each head on all 34 objects using settings fixed by cross-validation."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

import torch
from torch import nn

from src.utils.file_io import atomic_save
from experiments.regressor.models import create_model
from experiments.regressor.scoring import normalize_matrix

from fit import Fit
from inputs import HERE, prepare
from models import fit_linear, fit_residual
from prepare import write_json
from train_study import MODEL_ORDER, SEED


NEURAL = ("geometry_pose", "lvsm_mlp", "lvsm_pose")


def settings_from_folds(output):
    settings = defaultdict(list)
    references = {}
    for fold in range(5):
        folder = output / "folds" / f"all_objects_{fold}"
        with gzip.open(folder / "tuning.jsonl.gz", "rt") as stream:
            for line in stream:
                trial = json.loads(line)
                if trial["size"] == "full":
                    settings[trial["model"]].append(trial)
        if fold == 0:
            for model in NEURAL:
                references[model] = torch.load(folder / f"{model}.pt", weights_only=True)["state"]
    return settings, references


def modal(rows, fields):
    values = Counter(tuple(row["chosen"][key] for key in fields) for row in rows)
    return dict(zip(fields, min(values, key=lambda key: (-values[key], key)), strict=True))


def refit_neural(x, y, template, rows):
    fields = ("width", "lr", "dropout", "weight_decay")
    settings = modal(rows, fields)
    matching = [row for row in rows if all(row["chosen"][k] == v for k, v in settings.items())]
    histories = [
        next(trial["history"] for trial in row["trials"]
             if all(trial[k] == v for k, v in settings.items()))
        for row in matching
    ]
    epochs = round(median(row["chosen"]["best_epoch"] for row in matching))
    next_lr = [[settings["lr"], *[entry["lr"] for entry in history]] for history in histories]
    schedule = [median(levels[min(epoch, len(levels) - 1)] for levels in next_lr)
                for epoch in range(epochs)]
    columns = x[:, :template["embedding_dim"]] if template["head_type"] == "pose" else x
    config = {key: value for key, value in template.items() if key != "model"}
    scale = columns.std(0, unbiased=False).clamp_min(1e-5) if columns.shape[1] else columns.new_empty(0)
    config.update(input_mean=columns.mean(0), input_std=scale,
                  target_mean=float(y.mean()), target_std=float(y.std(unbiased=False).clamp_min(1e-6)),
                  dropout=settings["dropout"], head_hidden_dim=settings["width"])
    normalized = normalize_matrix(x, config)
    scaled_gain = (y - config["target_mean"]) / config["target_std"]
    torch.manual_seed(SEED)
    head = create_model(config)
    optimizer = torch.optim.AdamW(head.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    head.train()
    for lr in schedule:
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(head(normalized).flatten(), scaled_gain)
        loss.backward()
        optimizer.step()
    head.eval()
    with torch.no_grad():
        predictions = head(normalized).flatten() * config["target_std"] + config["target_mean"]
    return Fit(predictions, None, {**settings, "epochs": epochs, "lr_per_epoch": schedule},
               [], {**config, "model": head.state_dict()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--verified-inputs", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prep = (torch.load(args.verified_inputs, weights_only=True) if args.verified_inputs
            else prepare(args.results))
    rows, matrices, residual, y, _, _ = prep
    context_ids = sorted({(r["scene"], r["experiment"]) for r in rows})
    index = {name: i for i, name in enumerate(context_ids)}
    task_ids = torch.tensor([index[r["scene"], r["experiment"]] for r in rows])
    ids = torch.arange(len(y))
    settings, references = settings_from_folds(args.results)
    output = args.results / "refit_34"
    output.mkdir(exist_ok=True)
    report = {}
    for model in MODEL_ORDER:
        if model == "mean":
            fit = Fit(y.mean().repeat(len(y)), None, {}, [], {"offset": y.mean()})
        elif model in NEURAL:
            key = "pose_only" if model == "geometry_pose" else model
            fit = refit_neural(matrices[key], y, references[model], settings[model])
        elif model == "lvsm_context_residual":
            chosen = modal(settings[model], ("context_ridge", "candidate_ridge"))
            fit = fit_residual(residual, y, ids, ids, ids, task_ids,
                               context_penalties=(chosen["context_ridge"],),
                               candidate_penalties=(chosen["candidate_ridge"],))
        else:
            chosen = modal(settings[model], ("ridge",))
            fit = fit_linear(matrices[model], y, ids, ids, ids, (chosen["ridge"],))
        if not torch.isfinite(fit.prediction).all():
            raise ValueError(f"Nonfinite refit predictions for {model}.")
        chosen = {key: value for key, value in fit.chosen.items()
                  if key not in {"validation_mse", "context_index", "candidate_index"}}
        atomic_save({"head": model, "target": "delta-db", "chosen": chosen,
                     "training_objects": sorted({r["scene"] for r in rows}), "state": fit.checkpoint},
                    output / f"{model}.pt")
        report[model] = {"chosen": chosen, "training_mae_db": float((fit.prediction - y).abs().mean())}
        print(f"Refit {model} on all {len(y)} actions", flush=True)
    write_json(output / "fit_report.json", {
        "objects": len({r["scene"] for r in rows}), "contexts": len(context_ids), "actions": len(y),
        "evaluation": "Training fit only. See learning_curves.csv for held-out metrics.",
        "selection": "Modal validation-selected settings across full all-object folds. "
                     "Neural epochs and schedule use medians among matching runs.",
        "models": report,
    })


if __name__ == "__main__":
    main()
