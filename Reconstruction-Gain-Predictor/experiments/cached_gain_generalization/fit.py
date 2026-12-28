"""CPU fitting and full-validation selection for the fixed experiment grid."""
from dataclasses import dataclass
import time

import torch
from torch import nn

from src.utils.geometry import COVERAGE_DIM
from experiments.regressor.models import create_model
from experiments.regressor.scoring import normalize_matrix


@dataclass
class Fit:
    prediction: torch.Tensor
    validation: float | None
    chosen: dict
    trials: list
    checkpoint: dict | None = None


RIDGE_GRID = (0.01, 0.1, 1.0, 10.0)
NEURAL_GRID = (
    {"width": 32, "lr": 0.003, "dropout": 0.0, "weight_decay": 0.01},
    {"width": 64, "lr": 0.001, "dropout": 0.1, "weight_decay": 0.01},
    {"width": 32, "lr": 0.003, "dropout": 0.2, "weight_decay": 0.1},
)
MAX_EPOCHS = 140
PATIENCE = 20


def fit_ridge(x, y, train, validation, test):
    values = x.double()
    mean = values[train].mean(0)
    scale = values[train].std(0, unbiased=False).clamp_min(1e-5)
    values = (values - mean) / scale
    train_x = values[train]
    center = y[train].double().mean()
    centered = y[train].double() - center
    # The dual solve caps matrix size on small single-scene folds.
    dual = len(train_x) < train_x.shape[1]
    gram = train_x @ train_x.T if dual else train_x.T @ train_x
    rhs = centered if dual else train_x.T @ centered
    eye = torch.eye(len(gram), dtype=gram.dtype)
    trials = []
    candidates = []
    for ridge in RIDGE_GRID:
        weights = torch.linalg.solve(gram + ridge * len(train) * eye, rhs)
        if dual:
            weights = train_x.T @ weights
        val_mse = float((values[validation] @ weights + center - y[validation]).square().mean())
        trial = {"ridge": ridge, "validation_mse": val_mse}
        trials.append(trial)
        candidates.append(weights)
    best = min(range(len(trials)), key=lambda i: trials[i]["validation_mse"])
    result = trials[best]
    return Fit((values[test] @ candidates[best] + center).float(), result["validation_mse"], result, trials)


def ordered_pairs(y, group_id):
    # Compare only actions with a measured ordering within the same base reconstruction.
    delta = y[:, None] - y[None, :]
    first, second = torch.where((group_id[:, None] == group_id[None, :]) & (delta > 1e-6))
    return first, second


def objective(prediction, y, pairs=None):
    mse = (prediction - y).square().mean()
    if pairs is not None:
        first, second = pairs
        mse = mse + 0.5 * nn.functional.softplus(prediction[second] - prediction[first]).mean()
    return mse


def train_trial(model, settings, x, y, rank_pairs, trace=None):
    train_x, val_x = x
    train_y, val_y = y
    train_pairs, val_pairs = rank_pairs
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"],
                                  weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=6, min_lr=1e-5)
    history = []
    best = (float("inf"), 0, None)
    input_dropout = settings.get("embedding_dropout", 0.)
    embedding_dim = settings.get("embedding_dim", 0)
    l2 = settings.get("l2", 0.)
    if trace is not None:
        model.eval()
        with torch.no_grad():
            trace(0, model(train_x).flatten(), model(val_x).flatten(), settings["lr"])
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        inputs = train_x
        if input_dropout:
            embedding = nn.functional.dropout(train_x[:, :embedding_dim], p=input_dropout)
            inputs = torch.cat((embedding, train_x[:, embedding_dim:]), dim=1)
        loss = objective(model(inputs).flatten(), train_y, train_pairs)
        penalty = l2 * sum(p.square().sum() for p in model.parameters() if p.ndim > 1) if l2 else 0.
        (loss + penalty).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(val_x).flatten()
            monitor = float(objective(pred, val_y, val_pairs))
            mse = float(objective(pred, val_y))
            if trace is not None:
                trace(epoch, model(train_x).flatten(), pred, optimizer.param_groups[0]["lr"])
        if not torch.isfinite(torch.tensor(monitor)):
            raise ValueError("Nonfinite validation loss.")
        scheduler.step(monitor)
        history.append({"epoch": epoch, "train_objective": float(loss.detach()),
                        "validation_objective": monitor, "validation_normalized_mse": mse,
                        "lr": optimizer.param_groups[0]["lr"]})
        if monitor < best[0] - 1e-6:
            best = (monitor, epoch, {name: weights.clone() for name, weights in model.state_dict().items()})
        if epoch - best[1] >= PATIENCE:
            break
    return best, history


def fit_head(head, width, x, y, groups, task_ids, seed, ranking=False, *, grid=NEURAL_GRID, trace=None):
    train, validation, test = groups
    inputs = x[train, :width] if head == "pose" else x[train]
    center = y[train].mean()
    scale = float(y[train].std(unbiased=False).clamp_min(1e-6))
    config = {
        "model_type": "cached",
        "head_type": head,
        "input_dim": inputs.shape[1],
        "embedding_dim": width,
        "input_mean": inputs.mean(0),
        "input_std": (inputs.std(0, unbiased=False).clamp_min(1e-5)
                      if inputs.shape[1] else inputs.new_empty(0)),
        "target": "delta-db",
        "target_mean": float(center),
        "target_std": scale,
        "batch_size": 128,
        "format_version": 2,
    }
    if head == "coverage":
        config["input_mean"][-COVERAGE_DIM:] = 0
        config["input_std"][-COVERAGE_DIM:] = 1
    normalized = normalize_matrix(x, config)
    split_x = (normalized[train], normalized[validation])
    split_y = tuple((y[indices] - center) / scale for indices in (train, validation))
    rank_pairs = tuple(ordered_pairs(y[indices], task_ids[indices]) if ranking else None
                       for indices in (train, validation))
    assert all(pair is None or len(pair[0]) > 0 for pair in rank_pairs)

    best_monitor = float("inf")
    trials = []
    for settings in grid:
        start = time.perf_counter()
        torch.manual_seed(seed)
        trial_config = {**config, "dropout": settings["dropout"], "head_hidden_dim": settings["width"]}
        model = create_model(trial_config)
        trace_trial = None if trace is None else trace(settings, center, scale)
        (monitor, epoch, state), history = train_trial(
            model, {**settings, "embedding_dim": width}, split_x, split_y, rank_pairs, trace_trial,
        )
        result = {
            **settings,
            "validation_objective": monitor,
            "validation_mse": history[epoch - 1]["validation_normalized_mse"] * scale**2,
            "best_epoch": epoch,
        }
        trials.append({**result, "history": history, "seconds": time.perf_counter() - start})
        if monitor < best_monitor:
            best_monitor, best_config, best_result, best_state = monitor, trial_config, result, state
    model = create_model(best_config).eval()
    model.load_state_dict(best_state)
    with torch.no_grad():
        predicted = model(normalized[test]).flatten() * scale + center
    return Fit(predicted, best_result["validation_mse"], best_result, trials,
               {**best_config, "model": best_state})
