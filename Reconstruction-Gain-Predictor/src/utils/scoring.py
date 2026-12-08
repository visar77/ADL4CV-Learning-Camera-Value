"""Classifier inputs, probabilities, and held-out metrics."""
from collections import defaultdict

import numpy as np
import torch

from src.data.batches import collate_cameras, device_batch
from src.data.records import context_key
from src.models.classifier import Prediction, decode_probabilities, ranked_probability_score
from src.utils.geometry import relative_camera_poses

PATCH_MICROBATCH_SIZE = 4


def classifier_inputs(samples, store=None, *, include_intrinsics=False):
    if store is not None and store.spec["name"] != "dinov2":
        return store.matrix(samples)
    cameras = collate_cameras(samples)
    if store is not None:
        embeddings, indices = store.view_tensors(samples)
        result = {"embeddings": embeddings, "image_indices": indices,
                  "context_poses": cameras["context_poses"], "candidate_pose": cameras["candidate_pose"],
                  "mask": cameras["mask"]}
        if include_intrinsics:
            if cameras["context_intrinsics"] is None or cameras["candidate_intrinsics"] is None:
                raise ValueError("PRoPE requires calibrated context and candidate intrinsics.")
            result.update(context_intrinsics=cameras["context_intrinsics"],
                          candidate_intrinsics=cameras["candidate_intrinsics"])
        return result
    return relative_camera_poses(cameras["context_poses"], cameras["candidate_pose"], cameras["mask"]).flatten(1)


def select_inputs(inputs, indices):
    if isinstance(inputs, dict):
        return {name: value if name == "embeddings" else value[indices] for name, value in inputs.items()}
    return inputs[indices]


def inputs_to_device(inputs, device):
    if not isinstance(inputs, dict):
        return inputs.to(device)
    if inputs["embeddings"].ndim == 3:
        result = device_batch({name: value for name, value in inputs.items() if name != "embeddings"}, device)
        result["embeddings"] = inputs["embeddings"]
        return result
    return device_batch(inputs, device)


def classify(model, inputs, checkpoint):
    if checkpoint["model_kind"] == "lvsm":
        inputs = (inputs - checkpoint["input_mean"].to(inputs.device)) / checkpoint["input_std"].to(inputs.device)
    prediction = decode_probabilities(model(inputs), checkpoint["db_representatives"])
    if not all(torch.isfinite(value).all() for value in prediction):
        raise ValueError("Classifier returned nonfinite predictions.")
    return Prediction(*(value.cpu() for value in prediction))


def classify_batched(model, inputs, checkpoint):
    if not isinstance(inputs, dict) or inputs["embeddings"].ndim != 3:
        return classify(model, inputs, checkpoint)
    predictions = [
        classify(model, select_inputs(inputs, slice(offset, offset + PATCH_MICROBATCH_SIZE)), checkpoint)
        for offset in range(0, len(inputs["mask"]), PATCH_MICROBATCH_SIZE)
    ]
    return Prediction(*(torch.cat(values) for values in zip(*predictions, strict=True)))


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
