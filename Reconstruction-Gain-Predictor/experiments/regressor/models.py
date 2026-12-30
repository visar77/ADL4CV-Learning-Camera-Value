"""Construct trainable models and register frozen feature backbones."""
from torch import nn
import torch

from src.models.backbones.cnn import ContextPoseCNN
from src.models.backbones.lvsm import LVSMFeatureBackbone
from src.models.heads import CoverageGainHead, FeatureGainHead, PoseGainHead
from src.utils.geometry import camera_coverage, relative_camera_poses

MODELS = ("mean", "view-count", "geometry", "toy", "cached", "lvsm")
BACKBONES = {"lvsm": LVSMFeatureBackbone}
FEATURE_HEADS = {"mlp": FeatureGainHead, "coverage": CoverageGainHead, "pose": PoseGainHead}
DEFAULT_HEAD_WIDTH = {"mlp": 64, "coverage": 32, "pose": 32}


def feature_head_inputs(head_type, embeddings, poses, candidate, mask):
    if head_type == "pose":
        relations = relative_camera_poses(poses, candidate, mask)
        return torch.cat((embeddings, relations.flatten(1)), dim=-1)
    if head_type == "coverage":
        coverage = camera_coverage(poses, candidate, mask)
        return torch.cat((embeddings, coverage), dim=-1)
    return embeddings


def create_model(config):
    kind = config["model_type"]
    if kind == "toy":
        return ContextPoseCNN(image_size=config["image_size"], dropout=config.get("dropout", 0.))
    if kind in {"cached", "lvsm"}:
        head_type = config.get("head_type", "mlp")
        return FEATURE_HEADS[head_type](config["input_dim"], config.get("dropout", 0.),
                                        config.get("head_hidden_dim", DEFAULT_HEAD_WIDTH[head_type]),
                                        config.get("head_hidden_layers", 1))
    if kind in {"mean", "view-count", "geometry"}:
        return nn.Linear(config["input_dim"], 1)
    raise ValueError(f"Unknown model type {kind}")
