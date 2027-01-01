"""Classifier inputs, probabilities, and held-out metrics."""
from collections import defaultdict

import numpy as np
import torch

from src.data.batches import collate_cameras
from src.data.records import context_key
from src.models.classifier import Prediction, decode_probabilities, ranked_probability_score
from src.utils.geometry import relative_camera_poses


def classifier_inputs(samples, store=None):
    if store is not None:
        return store.matrix(samples)
    cameras = collate_cameras(samples)
    return relative_camera_poses(cameras["context_poses"], cameras["candidate_pose"], cameras["mask"]).flatten(1)


def classify(model, inputs, checkpoint):
    if checkpoint["model_kind"] == "lvsm":
        inputs = (inputs - checkpoint["input_mean"].to(inputs.device)) / checkpoint["input_std"].to(inputs.device)
    prediction = decode_probabilities(model(inputs), checkpoint["db_representatives"])
    if not all(torch.isfinite(value).all() for value in prediction):
        raise ValueError("Classifier returned nonfinite predictions.")
    return Prediction(*(value.cpu() for value in prediction))


def _average_ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts + 1) / 2)[inverse]


def classification_metrics(samples, prediction, gains, tiers):
    error = (prediction.tier - tiers).abs()
    top2 = prediction.probabilities.argsort(dim=1, descending=True, stable=True)[:, :2]
    top3 = prediction.probabilities.argsort(dim=1, descending=True, stable=True)[:, :3]
    result = {"samples": len(samples), "accuracy": (error == 0).float().mean().item(),
              "top2_accuracy": (top2 == tiers[:, None]).any(dim=1).float().mean().item(),
              "top3_accuracy": (top3 == tiers[:, None]).any(dim=1).float().mean().item(),
              "within_one": (error <= 1).float().mean().item(),
              "rps": ranked_probability_score(prediction.probabilities, tiers).item()}
    slates = defaultdict(list)
    for i, sample in enumerate(samples):
        slates[context_key(sample)].append(i)
    by_scene = defaultdict(list)
    for indices in slates.values():
        if len(indices) < 2:
            continue
        y, scores = gains[indices].numpy(), prediction.expected_tier[indices].numpy()
        picked = y[np.isclose(scores, scores.max(), rtol=1e-7, atol=1e-9)].mean()
        actual, predicted = _average_ranks(y), _average_ranks(scores)
        actual -= actual.mean()
        predicted -= predicted.mean()
        norm = np.linalg.norm(actual) * np.linalg.norm(predicted)
        rho = float(np.clip(actual @ predicted / norm, -1, 1)) if norm else None
        by_scene[samples[indices[0]].scene_id].append((rho, float(y.max() - picked)))

    def macro(index):
        scenes = [[row[index] for row in rows if row[index] is not None] for rows in by_scene.values()]
        scores = [np.mean(values) for values in scenes if values]
        return float(np.mean(scores)) if scores else None

    return {**result, "within_context_spearman": macro(0), "selection_regret_db": macro(1)}


def _tied_ranks(values):
    """Ranks in every row of [set,candidate]. Equal values share their mean rank."""
    above, below = values[:, :, None] > values[:, None], values[:, :, None] < values[:, None]
    return (above.float() - below.float()).sum(dim=2) / 2


def view_set_metrics(gains, tier_log_probs, truth, tiers):
    """Scores of predictions for whole view sets. gains, truth and true tiers: [set,candidate], tier_log_probs: [...,tier].

    Unlike classification_metrics(), the ranking scores average over view sets, not over objects.
    Redundant candidates all gain 0 dB, so equal values share a rank.
    """
    hits = tier_log_probs.argsort(dim=-1, descending=True) == tiers[..., None]
    ranks = [_tied_ranks(values) for values in (gains, truth)]
    a, b = (rank - rank.mean(dim=1, keepdim=True) for rank in ranks)
    picked = truth.gather(1, gains.argmax(dim=1, keepdim=True))[:, 0]
    return {"accuracy": hits[..., 0].float().mean().item(), "top2_accuracy": hits[..., :2].any(dim=-1).float().mean().item(),
            "log_loss": -tier_log_probs.gather(-1, tiers[..., None]).mean().item(),
            "spearman": ((a * b).sum(dim=1) / (a.norm(dim=1) * b.norm(dim=1)).clamp(min=1e-8)).mean().item(),
            "regret_db": (truth.amax(dim=1) - picked).mean().item(), "gain_mae_db": (gains - truth).abs().mean().item()}
