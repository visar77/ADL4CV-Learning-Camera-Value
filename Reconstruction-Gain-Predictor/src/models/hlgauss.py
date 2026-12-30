"""HL-Gauss: regression of a continuous gain as classification over histogram bins."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class ContinuousHLGaussLoss(nn.Module):
    """Cross-entropy against a Gaussian around the true gain, integrated over the bins.

    The model has num_bins outputs. Gains outside [min_val, max_val] are clamped."""

    def __init__(self, num_bins: int = 32, min_val: float = -.2, max_val: float = 3., sigma: float = .12):
        super().__init__()
        self.sigma = sigma
        edges = torch.linspace(min_val, max_val, num_bins + 1)
        self.register_buffer("edges", edges)
        self.register_buffer("centers", .5 * (edges[:-1] + edges[1:]))

    def targets(self, gains: torch.Tensor) -> torch.Tensor:
        y = gains.clamp(self.edges[0], self.edges[-1]).unsqueeze(-1)
        cdf = .5 * (1 + torch.erf((self.edges - y) / (math.sqrt(2) * self.sigma)))
        probabilities = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=1e-7)
        return probabilities / probabilities.sum(-1, keepdim=True)

    def forward(self, logits: torch.Tensor, gains: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        """Mean loss, or with weight (one per sample) the mean of the weighted losses."""
        losses = -(self.targets(gains) * F.log_softmax(logits, dim=-1)).sum(-1)
        return (losses if weight is None else losses * weight).mean()

    def predict_db(self, logits: torch.Tensor) -> torch.Tensor:
        return (F.softmax(logits, dim=-1) * self.centers).sum(-1)

    def tier_matrix(self, cutoffs: torch.Tensor) -> torch.Tensor:
        """[bins, tiers]: the share of each bin inside each tier, so softmax(logits) @ matrix gives tier probabilities.

        A bin that contains a cutoff is split in proportion to its width. The outer tiers are unbounded."""
        low = torch.cat((cutoffs.new_tensor([-torch.inf]), cutoffs))
        high = torch.cat((cutoffs, cutoffs.new_tensor([torch.inf])))
        start, end = self.edges[:-1, None], self.edges[1:, None]
        return (torch.minimum(end, high) - torch.maximum(start, low)).clamp_min(0) / (end - start)
