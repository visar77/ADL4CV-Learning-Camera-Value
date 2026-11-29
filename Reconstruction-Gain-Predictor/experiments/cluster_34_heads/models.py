"""Ridge models and a context mean plus candidate residual head."""
import torch

from fit import Fit, RIDGE_GRID
from refinement_models import within_center


def ridge_weights(x, y, penalties):
    """Return one ridge solution per penalty using a shared SVD or eigensystem."""
    if len(x) < x.shape[1]:
        values, vectors = torch.linalg.eigh(x @ x.T)
        fitted = x.T @ vectors
    else:
        values, vectors = torch.linalg.eigh(x.T @ x)
        fitted = vectors
        y = x.T @ y
    projected = vectors.T @ y
    values = values.clamp_min(0)
    return [fitted @ (projected / (values + penalty * len(x))[:, None])
            for penalty in penalties]


def normalized(x, train):
    x = x.double()
    mean = x[train].mean(0)
    scale = x[train].std(0, unbiased=False).clamp_min(1e-5)
    return (x - mean) / scale, mean, scale


def fit_linear(x, y, train, validation, evaluation, penalties=RIDGE_GRID):
    z, mean, scale = normalized(x, train)
    offset = y[train].double().mean()
    weights = ridge_weights(z[train], y[train, None].double() - offset, penalties)
    trials = [{"ridge": ridge,
               "validation_mse": float((z[validation] @ w + offset - y[validation, None]).square().mean())}
              for ridge, w in zip(penalties, weights, strict=True)]
    best = min(range(len(trials)), key=lambda i: trials[i]["validation_mse"])
    w = weights[best].flatten()
    return Fit((z[evaluation] @ w + offset).float(), trials[best]["validation_mse"],
               trials[best], trials, {"weight": w, "mean": mean, "scale": scale, "offset": offset})


def fit_residual(blocks, y, train, validation, evaluation, task_ids, *,
                 context_penalties=(.03, .3, 3.), candidate_penalties=(.03, .3, 3.)):
    """Fit within-context slopes and a calibrated context intercept from training slates."""
    context, candidate = blocks
    z, candidate_mean, candidate_scale = normalized(candidate, train)
    _, inverse, counts = task_ids[train].unique(return_inverse=True, return_counts=True)
    centered_x = within_center(z[train], inverse, counts)
    centered_y = within_center(y[train].double(), inverse, counts)
    candidate_weights = torch.cat(ridge_weights(centered_x, centered_y, candidate_penalties), dim=1)
    corrections = y[train, None].double() - z[train] @ candidate_weights
    context_target = corrections.new_zeros((len(counts), corrections.shape[1]))
    context_target.index_add_(0, inverse, corrections)
    context_target /= counts[:, None]

    # Training indices are ordered by context, with unique consecutive slates.
    groups, group_counts = task_ids[train].unique_consecutive(return_counts=True)
    if len(groups) != len(counts) or not torch.equal(groups, groups.sort().values):
        raise ValueError("Expected ascending, contiguous training contexts.")
    representatives = train[group_counts.cumsum(0) - group_counts]
    u, context_mean, context_scale = normalized(context, representatives)
    offset = context_target.mean(0)
    context_weights = ridge_weights(u[representatives], context_target - offset, context_penalties)
    candidate_validation = z[validation] @ candidate_weights
    trials = []
    for i, (ridge_context, weights) in enumerate(zip(context_penalties, context_weights, strict=True)):
        prediction = u[validation] @ weights + candidate_validation + offset
        for j, ridge_candidate in enumerate(candidate_penalties):
            trials.append({"context_ridge": ridge_context, "candidate_ridge": ridge_candidate,
                           "validation_mse": float((prediction[:, j] - y[validation]).square().mean()),
                           "context_index": i, "candidate_index": j})
    best = min(trials, key=lambda trial: trial["validation_mse"])
    i, j = best["context_index"], best["candidate_index"]
    wc, wq = context_weights[i][:, j].contiguous(), candidate_weights[:, j].contiguous()
    result = (u[evaluation] @ wc + z[evaluation] @ wq + offset[j]).float()
    checkpoint = {
        "context_weight": wc, "context_mean": context_mean, "context_scale": context_scale,
        "candidate_weight": wq, "candidate_mean": candidate_mean, "candidate_scale": candidate_scale,
        "offset": offset[j].clone(),
    }
    return Fit(result, best["validation_mse"], best, trials, checkpoint)
