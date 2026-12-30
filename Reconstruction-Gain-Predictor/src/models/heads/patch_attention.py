"""Head whose candidate camera token attends to every foreground patch of the context."""
from torch import Tensor, nn
import torch

from src.utils.geometry import RELATIVE_POSE_DIM
from .basic import FeatureGainHead


class PatchAttentionHead(nn.Module):
    """A candidate camera token that cross-attends to every foreground patch token of the context.

    tokens    [B, N, F]  patch tokens of all context views in one list; padding rows are ignored
    rays      [B, N, 6]  origin and direction of each patch's camera ray in the candidate frame
    mask      [B, N]     True for real patches
    candidate [B, 9]     the candidate pose in the context frame
    views     [B]        number of context views
    extra     [B, D]     optional candidate-specific features (D may be 0)

    Any number of views and patches works, and their order does not matter. token_dim=0 drops the patch
    content and leaves the rays alone, which is the control for what the backbone tokens add."""

    def __init__(self, token_dim: int, extra_dim: int = 0, *, width: int = 128, layers: int = 2, heads: int = 4,
                 dropout: float = .2, hidden_dim: int = 32, output_dim: int = 6):
        super().__init__()
        self.token_in = nn.Sequential(nn.Dropout(dropout), nn.Linear(token_dim, width)) if token_dim else None
        self.ray_in = nn.Sequential(nn.Linear(6, width), nn.GELU(), nn.Linear(width, width))
        self.key_norm = nn.LayerNorm(width)
        self.camera_in = nn.Sequential(nn.Linear(RELATIVE_POSE_DIM, width), nn.GELU(), nn.Linear(width, width))
        self.query_norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))
        self.attention = nn.ModuleList(nn.MultiheadAttention(width, heads, batch_first=True) for _ in range(layers))
        self.feedforward = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
            for _ in range(layers))
        self.out_norm = nn.LayerNorm(width)
        self.head = FeatureGainHead(width + 1 + extra_dim, dropout, hidden_dim, 1, output_dim=output_dim)

    def forward(self, tokens: Tensor, rays: Tensor, mask: Tensor, candidate: Tensor, views: Tensor,
                extra: Tensor) -> Tensor:
        keys = self.ray_in(rays)
        if self.token_in is not None:
            keys = keys + self.token_in(tokens)
        keys = self.key_norm(keys)
        camera = self.camera_in(candidate)[:, None]
        for norm, attention, feedforward in zip(self.query_norms, self.attention, self.feedforward):
            camera = camera + attention(norm(camera), keys, keys, key_padding_mask=~mask, need_weights=False)[0]
            camera = camera + feedforward(camera)
        count = views.to(candidate.dtype).log()[:, None]
        return self.head(torch.cat((self.out_norm(camera[:, 0]), count, extra), dim=-1))
