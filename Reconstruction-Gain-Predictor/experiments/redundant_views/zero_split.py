"""HL-Gauss whose targets never cross 0 dB, so that a gain of 0 or less can be told from a small positive one.

The usual target of an action with a gain of exactly 0 is a Gaussian centred on the class boundary: 47 % of it lies
in the class <= 0 dB and 50 % in 0-.25 dB, so a perfect model would still never predict <= 0 for a redundant view.
Here the bins on the wrong side of 0 are emptied and the rest is renormalized.
"""
import torch

from src.models.hlgauss import ContinuousHLGaussLoss


class ZeroSplitHLGaussLoss(ContinuousHLGaussLoss):
    def targets(self, gains):
        probabilities = super().targets(gains)
        probabilities = probabilities * ((self.centers > 0) == (gains.unsqueeze(-1) > 0))
        return probabilities / probabilities.sum(-1, keepdim=True)
