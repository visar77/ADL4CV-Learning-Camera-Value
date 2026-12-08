"""Load trained gain models and their matching frozen backbone weights."""
from pathlib import Path

import torch

from src.models.classifier import create_classifier
from src.models.dinov2 import DINOv2FeatureBackbone, dinov2_spec, resolve_dinov2_snapshot
from src.models.lvsm import LVSM_CHECKPOINT_NAME, LVSMFeatureBackbone
from src.utils.file_io import PROJECT_ROOT, file_sha256, resolve_reference
from src.utils.devices import compute_precision, resolve_device
from lvsm_features import compatible_implementation


def load_frozen_backbone(config, checkpoint_path=None, device="auto"):
    device = resolve_device(device)
    spec = config["backbone_spec"]
    if spec["name"] == "dinov2":
        if spec not in (dinov2_spec(), dinov2_spec("patches")):
            raise ValueError("Checkpoint uses an incompatible DINOv2 model or preprocessing.")
        backbone = DINOv2FeatureBackbone(resolve_dinov2_snapshot(checkpoint_path)).to(device).eval()
        backbone.compute_precision = "fp32"
        return backbone
    if not compatible_implementation(spec):
        raise ValueError("Checkpoint uses a different camera/input implementation.")
    if spec["name"] != "lvsm":
        raise ValueError("The classifier requires an LVSM feature checkpoint.")
    reference = checkpoint_path or config.get("backbone_checkpoint") or PROJECT_ROOT / LVSM_CHECKPOINT_NAME
    reference = Path(reference)
    if reference.is_file() and file_sha256(reference) != spec["checkpoint_sha256"]:
        raise ValueError("Backbone checkpoint hash does not match the trained head.")
    backbone = LVSMFeatureBackbone(reference, spec["image_size"], spec["latent_tokens"]).to(device).eval()
    if file_sha256(reference) != spec["checkpoint_sha256"]:
        raise ValueError("Downloaded backbone does not match this head; provide its original checkpoint.")
    backbone.compute_precision = compute_precision(spec["precision"], device)
    return backbone


def load_run(path, device="auto"):
    device = resolve_device(device)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "gain_classifier_v1":
        raise ValueError("Expected a classifier checkpoint from train.py. Use its experiment replay command for archived runs.")
    for name in ("dataset_path", "features_path", "views_root", "backbone_checkpoint"):
        if checkpoint.get(name):
            checkpoint[name] = resolve_reference(checkpoint[name], Path(path).resolve().parent)
    if checkpoint["model_kind"] == "dinov2" and checkpoint.get("head_version") != "dinov2-view-pose-v1":
        raise ValueError("This DINOv2 checkpoint uses an older head; train a new six-class checkpoint.")
    model = create_classifier(checkpoint["model_kind"], checkpoint["embedding_dim"],
                              checkpoint.get("pose_encoding", "none")).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    return checkpoint, model.eval()
