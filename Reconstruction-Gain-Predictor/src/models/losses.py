"""Losses for models that predict a distribution over the gain in dB instead of one logit per tier."""
import math

from torch import Tensor, nn
from torch.nn import functional as F
import torch

from src.models.classifier import GainTiers, Prediction, balance_weights

BINS = 32
MIN_GAIN = -0.2  # Lower end of the bins in dB. Gains outside the bins count as the first or last one.


def soft_tier_loss(log_probabilities: Tensor, levels: Tensor, sigma: float) -> Tensor:
    """Cross-entropy per sample against a Gaussian around the true tier, so near misses cost less than far ones."""
    tiers = torch.arange(log_probabilities.shape[1], device=levels.device)
    targets = (-(tiers - levels[:, None]).float().square() / (2 * sigma ** 2)).softmax(dim=1)
    return -(targets * log_probabilities).sum(dim=1)


def listnet_loss(predicted: Tensor, gains: Tensor, temperature: float) -> Tensor:
    """Cross-entropy between the softmax of true and predicted gains [view set, candidate], both in dB."""
    return -((gains / temperature).softmax(dim=1) * (predicted / temperature).log_softmax(dim=1)).sum(dim=1).mean()


class GainDistributionLoss(nn.Module):
    """HL-Gauss over BINS gain bins, plus a soft tier loss and ListNet ranking inside each view set.

    HL-Gauss is cross-entropy against a Gaussian around the true gain. The bins are summed into tiers for the tier
    loss, and their expected gain ranks the candidates. A weight of 0 turns the tier or the ranking loss off.
    `balance` holds the loss weights of tier_balance(), or None. They don't apply to the ranking.
    """

    def __init__(self, tiers: GainTiers, *, max_gain: float = 5.0, sigma: float = 0.12, tier_sigma: float = 0.6,
                 temperature: float = 0.5, tier_weight: float = 1.0, rank_weight: float = 1.0,
                 balance: Tensor | None = None):
        super().__init__()
        if not MIN_GAIN < tiers.cutoffs.min() <= tiers.cutoffs.max() < max_gain:
            raise ValueError(f"All tier limits must lie between {MIN_GAIN} and max_gain={max_gain} dB.")
        self.tiers, self.balance = tiers, balance
        self.sigma, self.tier_sigma, self.temperature = sigma, tier_sigma, temperature
        self.tier_weight, self.rank_weight = tier_weight, rank_weight
        edges = torch.linspace(MIN_GAIN, max_gain, BINS + 1)
        ends = torch.cat((edges[:1], tiers.cutoffs.to(edges), edges[-1:]))
        overlap = torch.minimum(edges[1:, None], ends[1:]) - torch.maximum(edges[:-1, None], ends[:-1])
        self.register_buffer("edges", edges)
        self.register_buffer("centers", (edges[:-1] + edges[1:]) / 2)
        self.register_buffer("to_tiers", overlap.clamp(min=0) / edges.diff()[:, None])  # A limit can split a bin.

    def expected_gain(self, logits: Tensor) -> Tensor:
        return logits.softmax(dim=1) @ self.centers

    def forward(self, logits: Tensor, gains: Tensor, candidates: int) -> Tensor:
        """Logits [samples,BINS] and gains [samples] in dB. Every `candidates` consecutive rows are one view set."""
        clipped = gains.clamp(self.edges[0], self.edges[-1])[:, None]
        cdf = (1 + torch.erf((self.edges - clipped) / (math.sqrt(2) * self.sigma))) / 2
        targets = cdf.diff(dim=1).clamp(min=1e-7)
        loss = -(targets / targets.sum(dim=1, keepdim=True) * logits.log_softmax(dim=1)).sum(dim=1)
        if self.tier_weight:
            log_tiers = (logits.softmax(dim=1) @ self.to_tiers).clamp(min=1e-7).log()
            loss = loss + self.tier_weight * soft_tier_loss(log_tiers, self.tiers.levels(gains), self.tier_sigma)
        if self.balance is not None:
            loss = loss * balance_weights(self.tiers.cutoffs, self.balance, gains)
        loss = loss.mean()
        if self.rank_weight:
            sets = (values.view(-1, candidates) for values in (self.expected_gain(logits), gains))
            loss = loss + self.rank_weight * listnet_loss(*sets, self.temperature)
        return loss

    def decode(self, logits: Tensor) -> Prediction:
        """Tier probabilities and the expected gain. Candidates are ranked by that gain, so it is also expected_tier."""
        probabilities = logits.softmax(dim=1) @ self.to_tiers
        gain = self.expected_gain(logits)
        return Prediction(probabilities, probabilities.argmax(dim=1), gain, gain)
