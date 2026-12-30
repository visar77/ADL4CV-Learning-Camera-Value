"""Head with a linear camera-coverage estimate."""
from torch import Tensor, nn

from src.utils.geometry import COVERAGE_DIM
from .basic import FeatureGainHead


class CoverageGainHead(nn.Module):
    """Linear camera-coverage estimate plus a candidate-conditioned correction."""

    def __init__(self, input_dim: int, dropout: float = 0.0,
                 hidden_dim: int = 32, hidden_layers: int = 1):
        super().__init__()
        self.coverage_gain = nn.Linear(COVERAGE_DIM, 1, bias=False)
        self.correction = FeatureGainHead(input_dim, dropout, hidden_dim, hidden_layers)

    def forward(self, inputs: Tensor) -> Tensor:
        coverage = inputs[..., -COVERAGE_DIM:]
        return self.coverage_gain(coverage) + self.correction(inputs)
