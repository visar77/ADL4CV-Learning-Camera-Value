"""Small-data gain regressors with separately regularized camera and LVSM inputs."""
from itertools import product

import torch


KERNEL_FACTORS = (0.01, 0.1, 1.0)


def make_kernel(inputs, train, mode):
    x = inputs.double()
    training = x[train]
    x = (x - training.mean(0)) / training.std(0, unbiased=False).clamp_min(1e-5)
    training = x[train]
    if mode == "linear":
        return x @ training.T / x.shape[1]
    distance = torch.cdist(x, training).square()
    bandwidth = distance[train].median().clamp_min(1e-8)
    return torch.exp(-distance / bandwidth)


def centered_kernel(kernel, train):
    row_mean = kernel.mean(1, keepdim=True)
    return kernel - row_mean - kernel[train].mean(0) + row_mean[train].mean()


def fit_kernel(blocks, target, train, validation, mode):
    kernels = [centered_kernel(make_kernel(x, train, mode), train) for x in blocks]
    training_blocks = [kernel[train] for kernel in kernels]
    val_blocks = [kernel[validation] for kernel in kernels]
    center = target[train].double().mean()
    centered = target[train].double() - center
    identity = torch.eye(len(train), dtype=torch.float64)

    def combined(parts, penalties):
        return sum(block / penalty for block, penalty in zip(parts, penalties, strict=True))

    trials = []
    best_loss = float("inf")
    for penalties in product(KERNEL_FACTORS, repeat=len(kernels)):
        gram = combined(training_blocks, penalties)
        weights = torch.linalg.solve(gram + identity, centered)
        val_prediction = combined(val_blocks, penalties) @ weights + center
        mse = float((val_prediction - target[validation]).square().mean())
        trials.append({"penalties": penalties, "validation_mse": mse})
        if mse < best_loss:
            best_loss, best_penalties, best_weights = mse, penalties, weights
    prediction = (combined(kernels, best_penalties) @ best_weights + center).float()
    return prediction, {"penalties": best_penalties, "validation_mse": best_loss, "trials": trials}
