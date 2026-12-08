"""The shared six-class heads, gain calibration, and probability calculations."""
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch.nn import functional as F

from .heads import DINOv2GainHead, FeatureGainHead, PoseGainHead, PRoPEGainHead

CLASSES = 6
WIDTH = 32
DROPOUT = .5


@dataclass(frozen=True)
class GainTiers:
    cutoffs: torch.Tensor
    representatives: torch.Tensor

    @classmethod
    def fit(cls, training_gains):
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


class Prediction(NamedTuple):
    probabilities: torch.Tensor
    tier: torch.Tensor
    expected_tier: torch.Tensor
    expected_gain_db: torch.Tensor


def create_classifier(kind, embedding_dim, pose_encoding="none"):
    if kind == "lvsm":
        return FeatureGainHead(embedding_dim, DROPOUT, WIDTH, output_dim=CLASSES)
    if kind == "pose-only":
        return PoseGainHead(0, DROPOUT, WIDTH, output_dim=CLASSES)
    if kind == "dinov2":
        if pose_encoding in {"prope", "prope-patches"}:
            return PRoPEGainHead(embedding_dim, DROPOUT, WIDTH, output_dim=CLASSES,
                                 patches=pose_encoding == "prope-patches")
        return DINOv2GainHead(embedding_dim, pose_encoding, DROPOUT, WIDTH, output_dim=CLASSES)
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
    observed = levels[:, None] <= torch.arange(CLASSES - 1, device=levels.device)
    return (cdf - observed.to(cdf.dtype)).square().mean()


def decode_probabilities(logits, representatives):
    probabilities = logits.softmax(dim=1)
    tiers = torch.arange(CLASSES, dtype=probabilities.dtype, device=probabilities.device)
    return Prediction(probabilities, probabilities.argmax(dim=1), probabilities @ tiers,
                      probabilities @ representatives.to(probabilities.device))
