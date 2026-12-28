"""Predict gains for labelled records and measure prediction and ranking quality.

For new images/cameras, use the public GainEstimator API in predict.py.
"""
from collections import defaultdict
from functools import partial
from pathlib import Path

from torch.utils.data import DataLoader
import torch

from src.data.batches import (
    collate_cameras,
    collate_gain_samples,
    device_batch,
    pose_features,
)
from experiments.regressor.models import feature_head_inputs
from src.utils.file_io import image_hashes
from experiments.regressor.checkpoints import load_frozen_backbone
from src.utils.devices import autocast_for, resolve_device
from src.data.records import context_key, input_key
from lvsm_features import FeatureStore, context_identity


def head_matrix(samples, embeddings, config):
    head_type = config.get("head_type", "mlp")
    if head_type == "mlp":
        return embeddings
    batch = collate_cameras(samples)
    return feature_head_inputs(head_type, embeddings, batch["context_poses"],
                               batch["candidate_pose"], batch["mask"])


def input_matrix(samples, config, features=None, backbone_checkpoint=None, device="auto"):
    """Build the inputs for a linear baseline or a frozen feature head."""
    kind = config["model_type"]
    if kind == "mean":
        return torch.zeros(len(samples), 1)
    if kind == "view-count":
        return pose_features(samples)[:, :1]
    if kind == "geometry":
        return pose_features(samples)
    if kind not in {"cached", "lvsm"}:
        return None
    path = features or config.get("features_path")
    if backbone_checkpoint is None and path and Path(path).is_file():
        store = FeatureStore(path)
        if store.identity != config.get("feature_identity", store.identity):
            raise ValueError("Feature-cache backbone/configuration does not match this head.")
        embeddings = store.matrix(samples)
    else:
        embeddings = _encode_samples(samples, config, backbone_checkpoint, resolve_device(device))
    return head_matrix(samples, embeddings, config)


@torch.no_grad()
def _encode_samples(samples, config, backbone_checkpoint, device):
    backbone = load_frozen_backbone(config, backbone_checkpoint, device)
    image_size = config["backbone_spec"]["image_size"]
    hashes = image_hashes(samples)
    contexts = {}
    values = []
    with autocast_for(backbone.compute_precision, device):
        for sample in samples:
            key = context_identity(sample, hashes)
            if key in contexts:
                batch = device_batch(collate_cameras([sample]), device)
            else:
                batch = device_batch(collate_gain_samples([sample], image_size), device)
                contexts[key] = backbone.encode_context(
                    batch["images"], batch["context_poses"], batch["mask"], batch["context_intrinsics"],
                )
            embedding = backbone.decode_candidates(
                contexts[key], batch["candidate_pose"][:, None], batch["candidate_intrinsics"][:, None],
            )
            values.append(embedding[0, 0].float().cpu())
    return torch.stack(values)


def _collate_toy(samples, image_size, target):
    batch = collate_gain_samples(samples, image_size)
    if target is not None:
        batch["targets"] = target_values(samples, target)
    return batch


def toy_loader(samples, config, shuffle=False, generator=None, device="auto", *, target=None):
    device = resolve_device(device)
    return DataLoader(samples, batch_size=config["batch_size"], shuffle=shuffle, generator=generator,
                      num_workers=config.get("num_workers", 0),
                      persistent_workers=config.get("num_workers", 0) > 0, pin_memory=torch.device(device).type == "cuda",
                      collate_fn=partial(_collate_toy, image_size=config["image_size"], target=target))


def forward_toy(model, batch, device):
    batch = device_batch(batch, device)
    return model(batch["images"], batch["context_poses"], batch["candidate_pose"], batch["mask"])


def predict_normalized(model, samples, config, device="auto", matrix=None):
    device = resolve_device(next(model.parameters()).device if device is None or str(device) == "auto" else device)
    if not samples:
        return torch.empty(0, 1)
    model.eval()
    values = []
    with torch.no_grad():
        if config["model_type"] == "toy":
            for batch in toy_loader(samples, config, device=device):
                values.append(forward_toy(model, batch, device).cpu())
        else:
            matrix = normalize_matrix(matrix, config)
            for chunk in matrix.split(config["batch_size"]):
                values.append(model(chunk.to(device)).cpu())
    return torch.cat(values)


def score_samples(checkpoint, model, samples, features=None, device="auto", backbone_checkpoint=None):
    device = resolve_device(next(model.parameters()).device if device is None or str(device) == "auto" else device)
    matrix = input_matrix(samples, checkpoint, features, backbone_checkpoint, device)
    normalized = predict_normalized(model, samples, checkpoint, device, matrix)
    return normalized * checkpoint["target_std"] + checkpoint["target_mean"]


DEFAULT_TARGET = "delta-db"


def target_values(samples, target):
    if target == "relative":
        return torch.tensor([[s.psnr_gain] for s in samples], dtype=torch.float32)
    values = []
    for sample in samples:
        base = sample.base_psnr
        if base is None:
            raise ValueError(
                f"Cannot derive a dB gain for {sample.scene_id}/{sample.experiment_id}/{sample.candidate_id}: "
                "the manifest record has no base_psnr. Use --target relative to train from the "
                "existing labels, or recover the base PSNR from saved reconstruction results."
            )
        if sample.candidate_psnr is None:
            # Older records can still carry the relative gain and the base score.
            gain_db = sample.psnr_gain * abs(base)
        else:
            gain_db = sample.candidate_psnr - base
        values.append([gain_db])
    return torch.tensor(values, dtype=torch.float32)


def normalize_matrix(matrix, config):
    mean = config["input_mean"].to(matrix.device)
    std = config["input_std"].to(matrix.device)
    if config.get("head_type") == "pose":
        width = config["embedding_dim"]
        embedding = (matrix[:, :width] - mean) / std
        return torch.cat((embedding, matrix[:, width:]), dim=1)
    return (matrix - mean) / std


def selection_metrics(samples, predictions, target=DEFAULT_TARGET):
    if not samples:
        return None
    predicted = torch.as_tensor(predictions, dtype=torch.float64).flatten()
    actual = target_values(samples, target).double().flatten()
    if len(predicted) != len(samples) or not torch.isfinite(predicted).all():
        raise ValueError("Predictions must be finite and match sample count.")
    error = predicted - actual
    result = {"samples": len(samples), "mae": error.abs().mean().item(),
              "rmse": error.square().mean().sqrt().item(), "target": target}
    db_scales = torch.tensor([abs(s.base_psnr) if s.base_psnr is not None else float("nan") for s in samples])
    if target == "delta-db":
        result["mae_db"] = result["mae"]
    elif torch.isfinite(db_scales).all():
        result["mae_db"] = (error.abs() * db_scales).mean().item()
    groups = defaultdict(list)
    for i, sample in enumerate(samples):
        groups[context_key(sample)].append(i)
    novelty = pose_features(samples)[:, 1].double()  # max-min positional novelty, like renderer blindspot.
    per_context = []
    def selected_gain(scores, gains):
        # Expected utility under uniform tie breaking; a constant predictor equals random.
        best = torch.isclose(scores, scores.max(), rtol=1e-7, atol=1e-9)
        return gains[best].mean().item()
    for key, indices in groups.items():
        # Repeated reconstructions are observations, not extra capture actions.
        actions = defaultdict(list)
        for i in indices:
            actions[input_key(samples[i])].append(i)
        ids = list(actions.values())
        gains = torch.tensor([actual[v].mean().item() for v in ids], dtype=torch.float64)
        scores = torch.tensor([predicted[v].mean().item() for v in ids], dtype=torch.float64)
        blindspot = torch.tensor([novelty[v].mean().item() for v in ids], dtype=torch.float64)
        picked = selected_gain(scores, gains)
        pair_scores = []
        for i in range(len(gains)):
            for j in range(i):
                delta = float(gains[i] - gains[j])
                if abs(delta) <= 1e-9:
                    continue
                diff = float(scores[i] - scores[j])
                pair_scores.append(.5 if abs(diff) <= 1e-9 else float(delta * diff > 0))
        per_context.append({"context": key, "scene": samples[indices[0]].scene_id,
                            "candidates": len(gains), "selected_gain": picked,
                            "oracle_gain": gains.max().item(), "regret": max(0., gains.max().item()-picked),
                            "random_gain": gains.mean().item(),
                            "blindspot_gain": selected_gain(blindspot, gains),
                            "pairwise_accuracy": sum(pair_scores)/len(pair_scores) if pair_scores else None})
    # Single-action contexts carry no ranking evidence.
    eligible = [g for g in per_context if g["candidates"] >= 2]
    names = ("selected_gain", "oracle_gain", "regret", "random_gain", "blindspot_gain", "pairwise_accuracy")
    scenes = defaultdict(list)
    for group in eligible:
        scenes[group["scene"]].append(group)
    scene_metrics = {}
    for scene, values in scenes.items():
        scene_metrics[scene] = {name: sum(g[name] for g in values if g[name] is not None) /
                              sum(g[name] is not None for g in values)
                              if any(g[name] is not None for g in values) else None for name in names}
    result["ranking_contexts"] = len(eligible)
    result["ranking"] = {name: sum(v[name] for v in scene_metrics.values() if v[name] is not None) /
                         sum(v[name] is not None for v in scene_metrics.values())
                         if any(v[name] is not None for v in scene_metrics.values()) else None for name in names}
    result["per_scene"] = scene_metrics
    result["per_context"] = per_context
    return result
