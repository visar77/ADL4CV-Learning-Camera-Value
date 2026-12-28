"""Context and candidate branches with a within-context gain error term."""
from itertools import product

import torch

from src.data.batches import collate_cameras
from lvsm_features import context_identity
from prediction_models import KERNEL_FACTORS, centered_kernel, make_kernel


WITHIN_WEIGHT = 1.0


def context_inputs(samples, image_digests, context_directory):
    """Use base cameras and frozen encoder latents, shared across candidate actions."""
    cameras = collate_cameras(samples)
    mask = cameras["mask"]
    poses = cameras["context_poses"].reshape(*mask.shape, 4, 4)
    directions = poses[..., :3, 2]
    angle = torch.acos((directions @ directions.transpose(1, 2)).clamp(-1, 1)) / torch.pi
    unique_pairs = torch.ones_like(angle, dtype=torch.bool).triu(diagonal=1)
    valid = mask[:, :, None] & mask[:, None, :] & unique_pairs
    geometry = torch.stack((
        mask.sum(1).float().log(),
        angle.masked_fill(~valid, torch.inf).amin((1, 2)),
        angle.masked_fill(~valid, 0).sum((1, 2)) / valid.sum((1, 2)),
        angle.masked_fill(~valid, -torch.inf).amax((1, 2)),
    ), dim=1)
    assert torch.isfinite(geometry).all(), "This experiment requires at least two base cameras."

    by_context = {}
    embeddings = []
    for sample in samples:
        key = context_identity(sample, image_digests)
        if key not in by_context:
            state = torch.load(context_directory / f"{key}.pt", map_location="cpu", weights_only=True)
            embedding = state["latents"][0].float().mean(0)
            assert embedding.shape == (768,) and torch.isfinite(embedding).all()
            by_context[key] = embedding
        embeddings.append(by_context[key])
    return (geometry, torch.stack(embeddings)), len(by_context)


def within_center(values, inverse, counts):
    values = values.reshape(len(values), -1)
    total = values.new_zeros((len(counts), values.shape[1]))
    total.index_add_(0, inverse, values)
    return values - (total / counts[:, None])[inverse]


def branch_kernels(blocks, train):
    parts = [centered_kernel(make_kernel(x, train, "linear"), train) for x in blocks]
    return sum(parts) / len(parts)


def fit_context_candidate(blocks, target, train, validation, context_ids, within_weight):
    kernels = [branch_kernels(branch, train) for branch in blocks]
    train_kernels = [kernel[train] for kernel in kernels]
    _, inverse, counts = context_ids[train].unique(return_inverse=True, return_counts=True)
    scale = (1 + within_weight)**.5 - 1

    def transform(values):
        values = values.reshape(len(values), -1)
        return values + scale * within_center(values, inverse, counts)

    # S @ X adds the weighted within-context squared error. The same
    # transform acts on both sides of the training Gram matrix.
    if within_weight:
        train_kernels = [transform(transform(k).T).T.contiguous() for k in train_kernels]
    center = target[train].double().mean()
    rhs = transform(target[train].double() - center).flatten()
    identity = torch.eye(len(train), dtype=torch.float64)
    trials = []
    best_loss = float("inf")
    for penalties in product(KERNEL_FACTORS, repeat=len(kernels)):
        gram = sum(k / penalty for k, penalty in zip(train_kernels, penalties, strict=True))
        weights = transform(torch.linalg.solve(gram + identity, rhs)).flatten()
        prediction = sum(k[validation] @ weights / penalty
                         for k, penalty in zip(kernels, penalties, strict=True)) + center
        mse = float((prediction - target[validation]).square().mean())
        trials.append({"penalties": penalties, "validation_mse_db2": mse})
        if mse < best_loss:
            best_loss, best_penalties, best_weights = mse, penalties, weights
    parts = [k @ best_weights / penalty for k, penalty in zip(kernels, best_penalties, strict=True)]
    return ((sum(parts) + center).float(), parts,
            {"within_weight": within_weight, "best_penalties": best_penalties,
             "validation_mse_db2": best_loss, "trials": trials})
