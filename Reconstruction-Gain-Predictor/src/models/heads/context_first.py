"""Context-first head: relate the context views to each other, then read the result out for one candidate."""
from torch import Tensor, nn
import torch

from src.utils.geometry import RELATIVE_POSE_DIM
from .basic import FeatureGainHead, ViewSelfAttention


class ContextFirstHead(nn.Module):
    """Relate the context views to each other first, then read the result out for one candidate.

    views     [B, V, F]  candidate-independent encodings of each context view (backbone tokens and
                         the view's pose in the context frame); padding rows are ignored
    mask      [B, V]     True for real views
    relative  [B, V, 9]  each context view in the candidate frame (relative_camera_poses without the flag)
    candidate [B, 9]     the candidate pose in the context frame
    extra     [B, D]     optional candidate-specific features (D may be 0)

    The context_layers self-attention blocks see no candidate information. The readout adds each
    view's relation to the candidate, then pools with candidate-query cross-attention, mean and max.
    With context_layers=0 the head is the same model without view-view relations."""

    def __init__(self, view_dim: int, extra_dim: int = 0, *, width: int = 64, context_layers: int = 2,
                 heads: int = 4, dropout: float = .2, hidden_dim: int = 32, output_dim: int = 6):
        super().__init__()
        self.view_in = nn.Sequential(nn.LayerNorm(view_dim), nn.Dropout(dropout), nn.Linear(view_dim, width),
                                     nn.GELU(), nn.Linear(width, width))
        self.context = nn.ModuleList(ViewSelfAttention(width, heads) for _ in range(context_layers))
        self.relation = nn.Sequential(nn.Linear(RELATIVE_POSE_DIM, width), nn.GELU(), nn.Linear(width, width))
        self.query = nn.Sequential(nn.Linear(RELATIVE_POSE_DIM, width), nn.GELU(), nn.Linear(width, width))
        self.readout_norm = nn.LayerNorm(width)
        self.readout = nn.MultiheadAttention(width, heads, batch_first=True)
        self.head = FeatureGainHead(3 * width + extra_dim, dropout, hidden_dim, 1, output_dim=output_dim)

    def encode_context(self, views: Tensor, mask: Tensor) -> Tensor:
        tokens = self.view_in(views)
        for block in self.context:
            tokens = block(tokens, ~mask)
        return tokens

    def forward(self, views: Tensor, mask: Tensor, relative: Tensor, candidate: Tensor, extra: Tensor) -> Tensor:
        keys = self.readout_norm(self.encode_context(views, mask) + self.relation(relative))
        query = self.query(candidate)[:, None]
        attended = self.readout(query, keys, keys, key_padding_mask=~mask, need_weights=False)[0][:, 0]
        valid = mask[..., None]
        mean = keys.masked_fill(~valid, 0).sum(1) / valid.sum(1)
        maximum = keys.masked_fill(~valid, -torch.inf).amax(1)
        return self.head(torch.cat((attended, mean, maximum, extra), dim=-1))
