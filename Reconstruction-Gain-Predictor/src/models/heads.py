"""Trainable heads mapping frozen embeddings and optional camera geometry to gain."""
from torch import Tensor, nn
from torch.nn import functional as F
import torch

from src.models.dinov2 import DINO_PATCH_GRID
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


def _projective_cameras(poses: Tensor, intrinsics: Tensor) -> tuple[Tensor, Tensor]:
    if intrinsics.shape != (*poses.shape[:-2], 4):
        raise ValueError("PRoPE requires normalized intrinsics [fx/W, fy/H, cx/W, cy/H] for each camera.")
    if (not torch.isfinite(poses).all() or not torch.isfinite(intrinsics).all()
            or (intrinsics[..., :2] <= 0).any()):
        raise ValueError("PRoPE requires finite poses and intrinsics with positive focal lengths.")
    bottom = poses.new_tensor([0., 0., 0., 1.]).expand_as(poses[..., 3, :])
    if not torch.allclose(poses[..., 3, :], bottom, atol=1e-5):
        raise ValueError("PRoPE camera-to-world poses must have bottom row [0, 0, 0, 1].")
    calibration = torch.eye(4, dtype=poses.dtype, device=poses.device).expand(*poses.shape[:-2], 4, 4).clone()
    calibration[..., 0, 0] = intrinsics[..., 0]
    calibration[..., 1, 1] = intrinsics[..., 1]
    calibration[..., 0, 2] = intrinsics[..., 2] - .5
    calibration[..., 1, 2] = intrinsics[..., 3] - .5
    return calibration @ torch.linalg.inv(poses), poses @ torch.linalg.inv(calibration)


def _projective_features(features: Tensor, matrix: Tensor) -> Tensor:
    width = features.shape[-1] // 2
    vectors = features[..., :width].reshape(*features.shape[:-1], -1, 4)
    transformed = torch.matmul(vectors, matrix.transpose(-1, -2)).reshape(*features.shape[:-1], width)
    return torch.cat((transformed, features[..., width:]), dim=-1)


def _patch_rotary(features: Tensor, cos_x: Tensor, sin_x: Tensor,
                  cos_y: Tensor, sin_y: Tensor, *, inverse=False) -> Tensor:
    projective, x_features, y_features = torch.split(
        features, [features.shape[-1] // 2, features.shape[-1] // 4, features.shape[-1] // 4], dim=-1,
    )

    def rotate(values, cosine, sine):
        first, second = values.chunk(2, dim=-1)
        if inverse:
            sine = -sine
        return torch.cat((cosine * first + sine * second, cosine * second - sine * first), dim=-1)

    return torch.cat((projective, rotate(x_features, cos_x, sin_x),
                      rotate(y_features, cos_y, sin_y)), dim=-1)


class PRoPEGainHead(nn.Module):
    """Projective camera-aware cross-attention over global or patch tokens."""

    def __init__(self, embedding_dim: int, dropout: float, hidden_dim: int, *,
                 output_dim: int, patches: bool = False):
        super().__init__()
        if hidden_dim < 8 or hidden_dim % 8:
            raise ValueError("PRoPE head width must be a positive multiple of 8.")
        self.register_buffer("image_mean", torch.zeros(embedding_dim))
        self.register_buffer("image_std", torch.ones(embedding_dim))
        self.view_encoder = nn.Sequential(nn.Linear(embedding_dim, hidden_dim), nn.GELU())
        self.query = nn.Parameter(torch.randn(hidden_dim) * .02)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.correction = FeatureGainHead(hidden_dim + 1, dropout, hidden_dim, output_dim=output_dim)
        self.patches = patches
        if patches:
            coordinates = torch.arange(DINO_PATCH_GRID)
            frequencies = 100.0 ** (-torch.arange(hidden_dim // 8) / (hidden_dim // 8))
            angles_x = coordinates.repeat(DINO_PATCH_GRID)[:, None] * frequencies
            angles_y = coordinates.repeat_interleave(DINO_PATCH_GRID)[:, None] * frequencies
            for name, value in (("cos_x", angles_x.cos()), ("sin_x", angles_x.sin()),
                                ("cos_y", angles_y.cos()), ("sin_y", angles_y.sin())):
                self.register_buffer(name, value, persistent=False)

    def _patch_views(self, inputs, mask):
        embeddings, indices = inputs["embeddings"], inputs["image_indices"]
        if (embeddings.ndim != 3 or embeddings.shape[1:] != (DINO_PATCH_GRID ** 2, len(self.image_mean))
                or indices.shape != mask.shape):
            raise ValueError("PRoPE patch inputs must contain a 16x16 feature grid for every image.")
        safe_indices = torch.where(mask, indices, indices[mask][0])
        selected, inverse = torch.unique(safe_indices.reshape(-1), return_inverse=True)
        features = embeddings.index_select(0, selected.to(embeddings.device))
        features = features.to(device=self.image_mean.device, dtype=self.image_mean.dtype)
        encoded = self.view_encoder((features - self.image_mean) / self.image_std)
        return encoded[inverse].reshape(*mask.shape, DINO_PATCH_GRID ** 2, -1)

    def _rotary(self, features, *, inverse=False):
        return _patch_rotary(features, self.cos_x, self.sin_x, self.cos_y, self.sin_y, inverse=inverse)

    def forward(self, inputs) -> Tensor:
        mask = inputs["mask"]
        if not mask.any(dim=1).all():
            raise ValueError("Every context must contain at least one valid camera.")
        context_intrinsics = inputs.get("context_intrinsics")
        candidate_intrinsics = inputs.get("candidate_intrinsics")
        if context_intrinsics is None or candidate_intrinsics is None:
            raise ValueError("PRoPE requires calibrated context and candidate intrinsics.")
        if context_intrinsics.shape != (*mask.shape, 4) or candidate_intrinsics.shape != (len(mask), 4):
            raise ValueError("PRoPE intrinsics must match the context and candidate camera counts.")

        context = inputs["context_poses"].reshape(*mask.shape, 4, 4)
        candidate = inputs["candidate_pose"].reshape(-1, 1, 4, 4)
        identity = torch.eye(4, dtype=context.dtype, device=context.device)
        context = torch.where(mask[..., None, None], context, identity)
        context_intrinsics = torch.where(mask[..., None], context_intrinsics,
                                         context_intrinsics.new_tensor([1., 1., .5, .5]))
        _, context_inverse = _projective_cameras(context, context_intrinsics)
        candidate_projection, _ = _projective_cameras(candidate, candidate_intrinsics[:, None])

        if self.patches:
            views = self._patch_views(inputs, mask)
            query = self.query[None, None].expand(len(mask), DINO_PATCH_GRID ** 2, -1)
            query = self._rotary(_projective_features(query, candidate_projection.transpose(-1, -2)))
            keys = self._rotary(_projective_features(self.key(views), context_inverse[:, :, None]))
            values = self._rotary(_projective_features(self.value(views), context_inverse[:, :, None]))
            keys, values = keys.flatten(1, 2), values.flatten(1, 2)
            valid = mask.repeat_interleave(DINO_PATCH_GRID ** 2, dim=1)
            attended = F.scaled_dot_product_attention(
                query[:, None], keys[:, None], values[:, None], attn_mask=valid[:, None, None, :],
            )[:, 0]
            attended = _projective_features(self._rotary(attended, inverse=True), candidate_projection).mean(1)
        else:
            images = inputs["embeddings"][inputs["image_indices"]]
            views = self.view_encoder((images - self.image_mean) / self.image_std)
            query = self.query[None, None].expand(len(mask), 1, -1)
            query = _projective_features(query, candidate_projection.transpose(-1, -2))
            keys = _projective_features(self.key(views), context_inverse)
            values = _projective_features(self.value(views), context_inverse)
            attended = F.scaled_dot_product_attention(
                query[:, None], keys[:, None], values[:, None], attn_mask=mask[:, None, None, :],
            )[:, 0]
            attended = _projective_features(attended, candidate_projection)[:, 0]
        count = mask.sum(1, keepdim=True).to(attended.dtype)
        return self.correction(torch.cat((attended, count.log()), dim=-1))
