"""Perceiver head over the patch features of posed context views, and the model that joins it to a backbone."""
from __future__ import annotations

from torch import Tensor, nn
import torch

from src.data.batches import prepare_images
from src.models.backbone import FeatureExtractor
from src.utils.geometry import world_to_candidate_frame


class PluckerRayEncoder(nn.Module):
    """The ray through every patch center as 6D Plücker coordinates in the candidate camera's frame.

    K is the intrinsic matrix, in pixels of an image of img_size, that all context views share.
    """

    def __init__(self, K: Tensor, img_size: tuple[int, int], grid_size: tuple[int, int], scene_scale: float = 1.0):
        super().__init__()
        if scene_scale <= 0:
            raise ValueError("scene_scale must be positive.")
        self.scene_scale = float(scene_scale)
        rows, columns = grid_size
        y = (torch.arange(rows, dtype=torch.float32) + 0.5) * (img_size[0] / rows)
        x = (torch.arange(columns, dtype=torch.float32) + 0.5) * (img_size[1] / columns)
        y, x = torch.meshgrid(y, x, indexing="ij")
        directions = torch.stack((x, y, torch.ones_like(x)), dim=-1) @ torch.linalg.inv(K.float()).T
        self.register_buffer("d_cam", nn.functional.normalize(directions, dim=-1))

    def forward(self, context: Tensor, candidate: Tensor) -> Tensor:
        """Poses [B,N,4,4] and [B,4,4] to directions and moments [B,N,rows,columns,6]."""
        rotation, center = world_to_candidate_frame(context, candidate)
        directions = torch.einsum("bnij,hwj->bnhwi", rotation, self.d_cam.to(rotation.dtype))
        origins = (center / self.scene_scale)[:, :, None, None].expand_as(directions)
        return torch.cat((directions, torch.cross(origins, directions, dim=-1)), dim=-1)


class PerceiverBlock(nn.Module):
    """The queries read all patch tokens, then exchange what they found."""

    def __init__(self, dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.q_norm1 = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.q_norm2 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(dim * 4, dim), nn.Dropout(dropout))

    def forward(self, queries: Tensor, tokens: Tensor, padding: Tensor) -> Tensor:
        normalized, tokens = self.q_norm1(queries), self.kv_norm(tokens)
        queries = queries + self.cross_attn(normalized, tokens, tokens, key_padding_mask=padding, need_weights=False)[0]
        normalized = self.q_norm2(queries)
        queries = queries + self.self_attn(normalized, normalized, normalized, need_weights=False)[0]
        return queries + self.ffn(self.ffn_norm(queries))


class MultiViewGlobalHead(nn.Module):
    """Pool the patch tokens of all context views into a few learned queries and predict one output vector."""

    def __init__(self, backbone_dim: int, out_dim: int, dim: int = 256, num_queries: int = 16, depth: int = 3,
                 num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.feat_proj = nn.Sequential(nn.Linear(backbone_dim, dim), nn.LayerNorm(dim))
        self.ray_proj = nn.Sequential(nn.Linear(6, dim), nn.GELU(), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.queries = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)
        self.blocks = nn.ModuleList(PerceiverBlock(dim, num_heads, dropout) for _ in range(depth))
        self.pool_score = nn.Linear(dim, 1)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim // 2), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(dim // 2, out_dim))

    def forward(self, features: Tensor, rays: Tensor, mask: Tensor) -> Tensor:
        """Features [B,N,H,W,C], rays [B,N,H,W,6] and valid views [B,N] to outputs [B,out_dim]."""
        padding = ~mask[:, :, None].expand(*features.shape[:2], features.shape[2] * features.shape[3]).flatten(1)
        tokens = (self.feat_proj(features) + self.ray_proj(rays)).flatten(1, 3).masked_fill(padding[..., None], 0.0)
        queries = self.queries.expand(len(features), -1, -1)
        for block in self.blocks:
            queries = block(queries, tokens, padding)
        weights = self.pool_score(queries).softmax(dim=1)
        return self.head((queries * weights).sum(dim=1))


class MultiViewCandidatePredictor(nn.Module):
    """Backbone features of the context views and their rays relative to a candidate camera, read by a Perceiver.

    Takes the tensors of collate_gain_samples(): images [B,N,3,H,W], camera-to-world poses in the OpenCV
    convention, flat or 4x4, and a mask that is True for real views. With out_dim=CLASSES the outputs are tier
    logits for decode_probabilities().

    Constructor arguments and weight names match new_src_code/model.py, so its checkpoints load with
    MultiViewCandidatePredictor(K=saved["K"], **saved["config"]).load_state_dict(saved["model"]).
    """

    def __init__(self, K: Tensor, out_dim: int, img_size: tuple[int, int] = (512, 512), scene_scale: float = 1.0,
                 backbone_name: str = "convnext_tiny", stride: int = 32, pool_factor: int = 1,
                 multi_layers: tuple[int, ...] | None = None, pretrained_backbone: bool = True,
                 freeze_backbone: bool = True, backbone_chunk_size: int | None = None, head_type: str = "perceiver",
                 dim: int = 256, num_queries: int = 16, depth: int = 3, num_heads: int = 8, dropout: float = 0.1,
                 cand_chunk_size: int = 8):
        super().__init__()
        if head_type != "perceiver":
            raise ValueError(f"Unknown head_type {head_type!r}; only 'perceiver' is available.")
        if img_size[0] != img_size[1]:
            raise ValueError("img_size must be square, like the images of collate_gain_samples().")
        self.image_size = img_size[0]
        self.cand_chunk_size = cand_chunk_size
        self.backbone = FeatureExtractor(backbone_name, stride, pretrained_backbone, freeze_backbone,
                                         chunk_size=backbone_chunk_size, pool_factor=pool_factor,
                                         multi_layers=multi_layers)
        self.ray_encoder = PluckerRayEncoder(K, img_size, self.backbone.grid_size(img_size), scene_scale)
        self.head = MultiViewGlobalHead(self.backbone.out_dim, out_dim, dim, num_queries, depth, num_heads, dropout)

    def encode_views(self, images: Tensor) -> Tensor:
        """Patch features [B,N,H,W,C]. They don't depend on the candidate, so they can be cached per image."""
        return self.backbone(prepare_images(images, self.image_size))

    def predict_from_features(self, features: Tensor, context_poses: Tensor, candidate_pose: Tensor,
                              mask: Tensor) -> Tensor:
        """Outputs [B,out_dim] for one candidate per context, or [B,M,out_dim] for candidates [B,M,16] or [B,M,4,4]."""
        if not mask.any(dim=1).all():
            raise ValueError("Every context must contain at least one valid camera.")
        context = context_poses.reshape(*mask.shape, 4, 4)
        if candidate_pose.shape[-1] == 16:
            candidate_pose = candidate_pose.unflatten(-1, (4, 4))
        if candidate_pose.ndim == 3:
            return self.head(features, self.ray_encoder(context, candidate_pose), mask)
        outputs = []
        for candidates in candidate_pose.split(self.cand_chunk_size, dim=1):
            count = candidates.shape[1]
            views, cameras, valid = (x.repeat_interleave(count, dim=0) for x in (features, context, mask))
            output = self.head(views, self.ray_encoder(cameras, candidates.flatten(0, 1)), valid)
            outputs.append(output.unflatten(0, (-1, count)))
        return torch.cat(outputs, dim=1)

    def forward(self, images: Tensor, context_poses: Tensor, candidate_pose: Tensor, mask: Tensor) -> Tensor:
        return self.predict_from_features(self.encode_views(images), context_poses, candidate_pose, mask)
