"""Trainable heads mapping frozen embeddings and optional camera geometry to gain."""
from torch import Tensor, nn
import torch

from src.utils.geometry import RELATIVE_POSE_DIM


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
