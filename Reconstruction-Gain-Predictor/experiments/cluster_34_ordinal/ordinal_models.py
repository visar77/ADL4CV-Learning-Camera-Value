"""Ordered gain targets and cumulative-logit heads over frozen inputs."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.regressor.models import create_model
from experiments.regressor.scoring import normalize_matrix
from fit import MAX_EPOCHS, NEURAL_GRID, PATIENCE


SCALES = (5, 10)
HEADS = ("geometry_pose", "lvsm_mlp", "lvsm_pose", "lvsm_context_additive")
CATEGORICAL_OUTPUTS = ("softmax_ce", "categorical_ordinal_bce")


@dataclass
class Calibration:
    cutoffs: torch.Tensor
    representatives: torch.Tensor

    def levels(self, gains):
        return torch.bucketize(gains.contiguous(), self.cutoffs, right=True).masked_fill(gains <= 0, 0)


def calibrate(gains, scale):
    """The only input is the full training pool of one outer fold."""
    positive = gains[gains > 0].sort().values
    decile_indices = torch.linspace(0, 1, 11, dtype=torch.float64)[1:-1].mul(len(positive)).round().long()
    deciles = positive[decile_indices]
    cutoffs = torch.cat((gains.new_zeros(1), deciles if scale == 10 else deciles[1::2]))
    if not torch.all(cutoffs.diff() > 0):
        raise ValueError("Non-distinct gain quantiles in this calibration pool.")
    levels = torch.bucketize(gains.contiguous(), cutoffs, right=True).masked_fill(gains <= 0, 0)
    representatives = torch.stack([
        gains[levels == level].mean() if (levels == level).any() else gains.new_zeros(())
        for level in range(scale + 1)
    ])
    return Calibration(cutoffs, representatives)


class OrderedHead(nn.Module):
    def __init__(self, score, initial_thresholds):
        super().__init__()
        self.score = score
        self.first = nn.Parameter(initial_thresholds[:1].clone())
        # Small strictly positive gaps preserve the threshold order throughout fitting.
        self.raw_gaps = nn.Parameter(torch.log(torch.expm1(initial_thresholds.diff().clamp_min(.01))))

    def forward(self, inputs):
        thresholds = torch.cat((self.first, self.first + F.softplus(self.raw_gaps).cumsum(0)))
        return self.score(inputs) - thresholds


def targets(levels, scale):
    return (levels[:, None] > torch.arange(scale)).float()


def decode(logits, calibration):
    survival = logits.sigmoid()
    probabilities = torch.cat((1 - survival[:, :1],
                               survival[:, :-1] - survival[:, 1:],
                               survival[:, -1:]), dim=1)
    median = (survival >= .5).sum(dim=1)
    expected_tier = survival.sum(dim=1)
    expected_db = probabilities @ calibration.representatives
    return probabilities, median, expected_tier, expected_db


def feature_matrix(name, matrices, residual):
    keys = {"geometry_pose": "pose_only", "lvsm_mlp": "lvsm_mlp", "lvsm_pose": "lvsm_pose"}
    if name == "lvsm_context_additive":
        return torch.cat(residual, dim=1)
    return matrices[keys[name]]


def build_score(config):
    if config["head_type"] == "additive":
        # The linear scalar score is the sum of separately standardized encoder
        # and candidate components. There is no cross-action input at inference.
        return nn.Linear(config["input_dim"], 1, bias=False)
    return create_model(config)


def build_classifier(config, initial, objective):
    if objective not in CATEGORICAL_OUTPUTS:
        return OrderedHead(build_score(config), initial)
    classes = len(initial)
    model = build_score(config)
    head_type = config["head_type"]
    if head_type == "additive":
        model = nn.Linear(config["input_dim"], classes)
        output = model
    elif head_type == "pose":
        model.pose_gain = nn.Linear(model.pose_gain.in_features, classes, bias=False)
        model.correction[-1] = nn.Linear(model.correction[-1].in_features, classes)
        output = model.correction[-1]
    else:
        model[-1] = nn.Linear(model[-1].in_features, classes)
        output = model[-1]
    with torch.no_grad():
        output.bias.copy_(initial)
    return model


def ordered_log_probabilities(logits):
    """Log of the class masses given descending cumulative logits."""
    upper, lower = logits[:, :-1], logits[:, 1:]
    gap = (upper - lower).clamp_min(torch.finfo(logits.dtype).eps)
    middle = F.logsigmoid(upper) + F.logsigmoid(-lower) + torch.log(-torch.expm1(-gap))
    return torch.cat((F.logsigmoid(-logits[:, :1]), middle, F.logsigmoid(logits[:, -1:])), dim=1)


def decode_classifier(logits, calibration, objective):
    if objective not in CATEGORICAL_OUTPUTS:
        return decode(logits, calibration)
    probabilities = logits.softmax(dim=1)
    cdf = probabilities.cumsum(dim=1)[:, :-1]
    median = (cdf <= .5).sum(dim=1)
    expected_tier = probabilities @ torch.arange(probabilities.shape[1], dtype=logits.dtype)
    return probabilities, median, expected_tier, probabilities @ calibration.representatives


def cumulative_logits(class_logits):
    """Log odds of being above each boundary under the categorical distribution."""
    lower = class_logits.logcumsumexp(dim=1)[:, :-1]
    upper = class_logits.flip((1,)).logcumsumexp(dim=1).flip((1,))[:, 1:]
    return upper - lower


def fit_head_ordinal(name, x, width, split, train_levels, validation_levels, calibration, seed, *,
                     objective="ordinal_bce", select_by_rps=False, grid=None):
    train, val, test = split
    head_type = "mlp" if name == "lvsm_mlp" else "additive" if name == "lvsm_context_additive" else "pose"
    embedding_dim = 0 if name == "geometry_pose" else width
    features = x[train, :embedding_dim] if head_type == "pose" else x[train]
    std = features.std(0, unbiased=False).clamp_min(1e-5) if features.shape[1] else features.new_empty(0)
    base = {
        "model_type": "cached", "head_type": head_type,
        "embedding_dim": embedding_dim, "input_dim": features.shape[1],
        "input_mean": features.mean(0), "input_std": std,
    }
    z = normalize_matrix(x, base)
    train_x, val_x, test_x = (z[indices] for indices in split)
    scale = len(calibration.cutoffs)
    train_y, val_y = (targets(labels, scale) for labels in (train_levels, validation_levels))
    mean_cdf = (train_y.sum(dim=0) + .5) / (len(train_y) + 1)
    initial = -torch.logit(mean_cdf)
    if objective in CATEGORICAL_OUTPUTS:
        counts = torch.bincount(train_levels, minlength=scale + 1).float() + .5
        initial = (counts / counts.sum()).log()
    if objective == "ordinal_bce":
        optimize = F.binary_cross_entropy_with_logits
        loss_targets = (train_y, val_y)
    elif objective == "categorical_ordinal_bce":
        optimize = lambda logits, labels: F.binary_cross_entropy_with_logits(cumulative_logits(logits), labels)
        loss_targets = (train_y, val_y)
    elif objective == "ordered_ce":
        optimize = lambda logits, labels: F.nll_loss(ordered_log_probabilities(logits), labels)
        loss_targets = (train_levels, validation_levels)
    else:
        optimize = F.cross_entropy
        loss_targets = (train_levels, validation_levels)

    def validation_score(logits):
        if select_by_rps:
            probabilities, _, _, _ = decode_classifier(logits, calibration, objective)
            return (probabilities.cumsum(dim=1)[:, :-1] - (1 - val_y)).square().mean()
        return optimize(logits, loss_targets[1])

    if grid is None:
        grid = NEURAL_GRID
        if head_type == "additive":
            grid = tuple({"width": 1, "lr": .003, "dropout": 0., "weight_decay": wd}
                         for wd in (.01, .1, 1.))
    best_global = (float("inf"), None, None, None)
    trials = []
    for settings in grid:
        torch.manual_seed(seed)
        config = {**base, "dropout": settings["dropout"], "head_hidden_dim": settings["width"]}
        model = build_classifier(config, initial, objective)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=6, min_lr=1e-5)
        best = (float("inf"), 0, None)
        trace = []
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = optimize(model(train_x), loss_targets[0])
            loss.backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                monitor = float(validation_score(model(val_x)))
            if not math.isfinite(monitor):
                raise ValueError(f"Nonfinite validation loss for {name}, {objective}.")
            scheduler.step(monitor)
            trace.append([float(loss.detach()), monitor, optimizer.param_groups[0]["lr"]])
            if monitor < best[0] - 1e-6:
                best = (monitor, epoch, {k: value.clone() for k, value in model.state_dict().items()})
            if epoch - best[1] >= PATIENCE:
                break
        selection_key = "validation_rps" if select_by_rps else f"validation_{objective}"
        chosen = {**settings, "epoch": best[1], selection_key: best[0]}
        trials.append({**chosen, "epoch_trace": trace})
        if best[0] < best_global[0]:
            best_global = (best[0], config, best[2], chosen)
    monitor, config, state, chosen = best_global
    model = build_classifier(config, initial, objective).eval()
    model.load_state_dict(state)
    with torch.no_grad():
        output = decode_classifier(model(test_x), calibration, objective)
    return output, monitor, chosen, trials, {"config": config, "initial": initial, "model": state}
