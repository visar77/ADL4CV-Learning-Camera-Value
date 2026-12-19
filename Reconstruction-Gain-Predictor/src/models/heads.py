"""Trainable heads mapping frozen embeddings and optional camera geometry to gain."""
from torch import Tensor, nn
import torch

from src.utils.geometry import (
    RELATIVE_POSE_DIM,
    relative_camera_poses,
)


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


class ViewSelfAttention(nn.Module):
    """Pre-norm transformer block over the per-view tokens of one context, padding masked out.

    The residual branches start at zero, so a fresh block is the identity and the head begins
    exactly like the pooling-only encoder."""

    def __init__(self, width: int, heads: int = 2):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        for layer in (self.attention.out_proj, self.feedforward[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, tokens: Tensor, padding: Tensor) -> Tensor:
        normed = self.attention_norm(tokens)
        tokens = tokens + self.attention(normed, normed, normed, key_padding_mask=padding, need_weights=False)[0]
        return tokens + self.feedforward(self.feedforward_norm(tokens))


class PoseGainHead(nn.Module):
    """Encode each full context-to-candidate pose before pooling across views.

    With ``attention_layers > 0`` the per-view tokens pass through self-attention blocks before
    pooling, so each view's token can depend on the other context views (e.g. redundancy)."""

    def __init__(self, embedding_dim: int, dropout: float = 0.0,
                 hidden_dim: int = 32, hidden_layers: int = 1, *, output_dim: int = 1,
                 attention_layers: int = 0, attention_heads: int = 2, relation_width: int = 16):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.pose_encoder = nn.Sequential(nn.Linear(RELATIVE_POSE_DIM, relation_width), nn.GELU())
        summary_dim = 2 * relation_width + 1
        self.pose_gain = nn.Linear(summary_dim, output_dim, bias=False)
        self.correction = FeatureGainHead(embedding_dim + summary_dim, dropout, hidden_dim, hidden_layers,
                                          output_dim=output_dim)
        # Built last so a seed gives the same shared weights with and without attention.
        self.view_attention = nn.ModuleList(ViewSelfAttention(relation_width, attention_heads) for _ in range(attention_layers))

    def forward(self, inputs: Tensor) -> Tensor:
        embedding = inputs[:, :self.embedding_dim]
        views = inputs[:, self.embedding_dim:].reshape(len(inputs), -1, RELATIVE_POSE_DIM + 1)
        valid = views[..., -1:].bool()
        tokens = self.pose_encoder(views[..., :-1])
        for block in self.view_attention:
            tokens = block(tokens, ~valid[..., 0])
        count = valid.sum(1).to(tokens.dtype)
        mean = tokens.masked_fill(~valid, 0).sum(1) / count
        maximum = tokens.masked_fill(~valid, -torch.inf).amax(1)
        summary = torch.cat((mean, maximum, count.log()), dim=-1)
        return self.pose_gain(summary) + self.correction(torch.cat((embedding, summary), dim=-1))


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
