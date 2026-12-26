"""The shared gain head, tier calibration, and probability calculations."""
import os
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch.nn import functional as F

from .heads import FeatureGainHead, PoseGainHead

# GAIN_TIERS chooses the tiers. It is read once, at import.
#   dynamic (default): tier 0 holds gains up to 0 dB; tiers 1-5 are equal shares of the positive training gains.
#   fixed: five tiers split at FIXED_CUTOFFS dB. Tier 0 holds every gain below the first limit, negative ones included.
TIER_SCHEME = os.environ.get("GAIN_TIERS", "dynamic")
if TIER_SCHEME not in ("dynamic", "fixed"):
    raise ValueError(f"Unknown GAIN_TIERS {TIER_SCHEME!r}: use dynamic or fixed.")
FIXED_CUTOFFS = (0.25, 0.5, 1.0, 2.0)
CLASSES = len(FIXED_CUTOFFS) + 1 if TIER_SCHEME == "fixed" else 6
# TIER_BALANCE=inverse weights the per-candidate tier and HL-Gauss losses by 1 / (share of the candidate's tier in the
# training split), normalised to mean 1 over the training candidates. In expectation this is oversampling the rare tiers,
# without breaking up the view sets that ListNet ranks. Only train_other_models.py and the new_src_code losses read it.
TIER_BALANCE = os.environ.get("TIER_BALANCE", "none")
if TIER_BALANCE not in ("none", "inverse"):
    raise ValueError(f"Unknown TIER_BALANCE {TIER_BALANCE!r}: use none or inverse.")
WIDTH = 32
DROPOUT = .3


@dataclass(frozen=True)
class GainTiers:
    cutoffs: torch.Tensor
    representatives: torch.Tensor

    @classmethod
    def fit(cls, training_gains):
        if TIER_SCHEME == "fixed":
            cutoffs = training_gains.new_tensor(FIXED_CUTOFFS)
            levels = cls(cutoffs, training_gains.new_empty(0)).levels(training_gains)
            reps = torch.stack([training_gains[levels == k].mean() if (levels == k).any()
                                else training_gains.new_zeros(()) for k in range(CLASSES)])
            return cls(cutoffs, reps)
        positive = training_gains[training_gains > 0].sort().values
        if len(positive) < CLASSES - 1:
            raise ValueError(f"Calibration needs at least {CLASSES - 1} positive gains in the training split.")
        quantiles = torch.linspace(0, 1, CLASSES, dtype=torch.float64, device=positive.device)[1:-1]
        indices = (quantiles * len(positive)).round().long()
        cutoffs = torch.cat((positive.new_zeros(1), positive[indices]))
        if not (cutoffs.diff() > 0).all():
            raise ValueError(f"Training gain quantiles must define {CLASSES - 1} distinct positive tiers.")
        levels = cls(cutoffs, training_gains.new_empty(0)).levels(training_gains)
        reps = torch.stack([training_gains[levels == k].mean() if (levels == k).any()
                            else training_gains.new_zeros(()) for k in range(CLASSES)])
        return cls(cutoffs, reps)

    def levels(self, gains):
        cutoffs = self.cutoffs.to(gains.device)
        return torch.bucketize(gains.contiguous(), cutoffs, right=True).masked_fill(gains <= 0, 0)


def tier_balance(tiers, training_gains):
    """The loss weight of every tier under TIER_BALANCE=inverse, or None. Empty tiers get 0."""
    if TIER_BALANCE == "none":
        return None
    levels = tiers.levels(training_gains)
    counts = torch.bincount(levels, minlength=CLASSES).double()
    weights = torch.where(counts > 0, 1 / counts.clamp(min=1), 0.0)
    return (weights / weights[levels].mean()).float()


def balance_weights(cutoffs, weights, gains):
    """Per-candidate weights for a tensor of gains in dB, any shape; None stays None."""
    if weights is None:
        return None
    return weights.to(gains.device)[GainTiers(cutoffs, cutoffs.new_empty(0)).levels(gains)]


class Prediction(NamedTuple):
    probabilities: torch.Tensor
    tier: torch.Tensor
    expected_tier: torch.Tensor
    expected_gain_db: torch.Tensor


def create_classifier(kind, embedding_dim, *, dropout=None):
    dropout = DROPOUT if dropout is None else dropout
    if kind == "lvsm":
        return FeatureGainHead(embedding_dim, dropout, WIDTH, output_dim=CLASSES)
    if kind == "pose-only":
        return PoseGainHead(0, dropout, WIDTH, output_dim=CLASSES)
    raise ValueError(f"Unknown classifier model {kind!r}.")


def classification_loss(logits, levels, loss, *, label_smoothing=0.0):
    if loss == "softmax-ce":
        return F.cross_entropy(logits, levels, label_smoothing=label_smoothing)
    if loss != "ordinal-bce":
        raise ValueError(f"Unknown classifier loss {loss!r}.")
    # Cumulative class probabilities expressed as log odds for stable BCE.
    lower = logits.logcumsumexp(dim=1)[:, :-1]
    upper = logits.flip((1,)).logcumsumexp(dim=1).flip((1,))[:, 1:]
    boundaries = torch.arange(CLASSES - 1, device=levels.device)
    above = (levels[:, None] > boundaries).to(logits.dtype)
    if label_smoothing:
        # Cumulative targets induced by mixing the tier labels with a uniform distribution.
        uniform_above = (CLASSES - 1 - boundaries).to(logits.dtype) / CLASSES
        above = above.lerp(uniform_above, label_smoothing)
    return F.binary_cross_entropy_with_logits(upper - lower, above)


def ranked_probability_score(probabilities, levels):
    cdf = probabilities.cumsum(dim=1)[:, :-1]
    observed = levels[:, None] <= torch.arange(cdf.shape[1], device=levels.device)
    return (cdf - observed.to(cdf.dtype)).square().mean()


def decode_probabilities(logits, representatives):
    probabilities = logits.softmax(dim=1)
    tiers = torch.arange(probabilities.shape[1], dtype=probabilities.dtype, device=probabilities.device)
    return Prediction(probabilities, probabilities.argmax(dim=1), probabilities @ tiers,
                      probabilities @ representatives.to(probabilities.device))
