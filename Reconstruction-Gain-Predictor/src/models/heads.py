"""Trainable heads mapping frozen embeddings and optional camera geometry to gain."""
from torch import Tensor, nn
import torch

from src.utils.geometry import (
    RELATIVE_POSE_DIM,
    relative_camera_poses,
)

ABSOLUTE_POSE_DIM = 9


class FeatureGainHead(nn.Sequential):
    def __init__(self, feature_dim: int, dropout: float = 0.0,
                 hidden_dim: int = 64, hidden_layers: int = 1, *, output_dim: int = 1):
        if hidden_dim < 1 or hidden_layers < 1:
            raise ValueError("Gain-head width and hidden-layer count must be positive.")
        layers = []
        input_dim = feature_dim
        for _ in range(hidden_layers):
            layers.extend((nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, output_dim))
        super().__init__(*layers)


class PoseGainHead(nn.Module):
    """Encode each full context-to-candidate pose before pooling across views."""

    def __init__(self, embedding_dim: int, dropout: float = 0.0,
                 hidden_dim: int = 32, hidden_layers: int = 1, *, output_dim: int = 1):
        super().__init__()
        self.embedding_dim = embedding_dim
        relation_width = 16
        self.pose_encoder = nn.Sequential(nn.Linear(RELATIVE_POSE_DIM, relation_width), nn.GELU())
        summary_dim = 2 * relation_width + 1
        self.pose_gain = nn.Linear(summary_dim, output_dim, bias=False)
        self.correction = FeatureGainHead(embedding_dim + summary_dim, dropout, hidden_dim, hidden_layers,
                                          output_dim=output_dim)

    def forward(self, inputs: Tensor) -> Tensor:
        embedding = inputs[:, :self.embedding_dim]
        views = inputs[:, self.embedding_dim:].reshape(len(inputs), -1, RELATIVE_POSE_DIM + 1)
        valid = views[..., -1:].bool()
        tokens = self.pose_encoder(views[..., :-1])
        count = valid.sum(1).to(tokens.dtype)
        mean = tokens.masked_fill(~valid, 0).sum(1) / count
        maximum = tokens.masked_fill(~valid, -torch.inf).amax(1)
        summary = torch.cat((mean, maximum, count.log()), dim=-1)
        return self.pose_gain(summary) + self.correction(torch.cat((embedding, summary), dim=-1))


class SinusoidalPoseEncoding(nn.Module):
    def __init__(self, frequencies: int = 4):
        super().__init__()
        self.register_buffer("frequencies", torch.pi * 2.0 ** torch.arange(frequencies),
                             persistent=False)
        self.output_dim = ABSOLUTE_POSE_DIM * (1 + 2 * frequencies)

    def forward(self, poses: Tensor) -> Tensor:
        angles = poses[..., None] * self.frequencies
        return torch.cat((poses, angles.sin().flatten(-2), angles.cos().flatten(-2)), dim=-1)


def _absolute_pose_components(poses: Tensor) -> Tensor:
    rotation = poses[..., :3, :2].transpose(-2, -1).flatten(-2)
    return torch.cat((poses[..., :3, 3], rotation), dim=-1)


class DINOv2GainHead(nn.Module):
    """Pool per-image embeddings, optionally paired with camera poses."""

    def __init__(self, embedding_dim: int, pose_encoding: str, dropout: float,
                 hidden_dim: int, *, output_dim: int):
        super().__init__()
        if pose_encoding not in {"none", "ape", "relative"}:
            raise ValueError(f"Unknown pose encoding {pose_encoding!r}.")
        self.pose_encoding = pose_encoding
        self.register_buffer("image_mean", torch.zeros(embedding_dim))
        self.register_buffer("image_std", torch.ones(embedding_dim))
        self.pose_features = SinusoidalPoseEncoding() if pose_encoding != "none" else None
        pose_dim = self.pose_features.output_dim if self.pose_features is not None else ABSOLUTE_POSE_DIM
        view_dim = embedding_dim + (pose_dim if self.pose_features is not None else 0)
        self.view_encoder = nn.Sequential(nn.Linear(view_dim, hidden_dim), nn.GELU())
        candidate_dim = 0 if pose_encoding == "relative" else pose_dim
        self.correction = FeatureGainHead(hidden_dim + candidate_dim + 1, dropout, hidden_dim,
                                          output_dim=output_dim)

    def forward(self, inputs) -> Tensor:
        mask = inputs["mask"]
        if not mask.any(dim=1).all():
            raise ValueError("Every context must contain at least one valid camera.")
        images = inputs["embeddings"][inputs["image_indices"]]
        images = (images - self.image_mean) / self.image_std
        candidate = None
        if self.pose_encoding == "relative":
            context = relative_camera_poses(inputs["context_poses"], inputs["candidate_pose"], mask)
            images = torch.cat((images, self.pose_features(context[..., :RELATIVE_POSE_DIM])), dim=-1)
        else:
            context = inputs["context_poses"].reshape(*mask.shape, 4, 4)
            candidate = inputs["candidate_pose"].reshape(-1, 4, 4)
            context = _absolute_pose_components(context)
            candidate = _absolute_pose_components(candidate)
            if self.pose_features is not None:
                images = torch.cat((images, self.pose_features(context)), dim=-1)
                candidate = self.pose_features(candidate)
        views = self.view_encoder(images).masked_fill(~mask[..., None], 0)
        count = mask.sum(1, keepdim=True).to(views.dtype)
        summary = [views.sum(1) / count]
        if candidate is not None:
            summary.append(candidate)
        summary.append(count.log())
        summary = torch.cat(summary, dim=-1)
        return self.correction(summary)
