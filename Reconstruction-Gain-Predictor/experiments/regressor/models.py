"""Construct trainable models and register frozen feature backbones."""
from torch import Tensor, nn
import torch

from .cnn import ContextPoseCNN
from src.models.heads import FeatureGainHead, PoseGainHead
from src.utils.geometry import COVERAGE_DIM, camera_coverage, relative_camera_poses
from src.models.lvsm import LVSMFeatureBackbone

MODELS = ("mean", "view-count", "geometry", "toy", "cached", "lvsm")
BACKBONES = {"lvsm": LVSMFeatureBackbone}


class CoverageGainHead(nn.Module):
    """Linear camera-coverage estimate plus a candidate-conditioned correction."""

    def __init__(self, input_dim: int, dropout: float = 0.0,
                 hidden_dim: int = 32, hidden_layers: int = 1):
        super().__init__()
        self.coverage_gain = nn.Linear(COVERAGE_DIM, 1, bias=False)
        self.correction = FeatureGainHead(input_dim, dropout, hidden_dim, hidden_layers)

    def forward(self, inputs: Tensor) -> Tensor:
        coverage = inputs[..., -COVERAGE_DIM:]
        return self.coverage_gain(coverage) + self.correction(inputs)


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
