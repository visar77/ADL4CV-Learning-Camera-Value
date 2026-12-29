"""TwoShapeNet: predicts the gain of a candidate from what is still unknown about the shape of the object.

Perceiver14V2 knows the surface that the depth maps show. Large gains mostly come from something else: stray geometry in the
space that the outlines of the context images leave open. src/data/shape_numbers.py measures this space, and here these
numbers make the queries:
- Every test view is a query made of numbers only: its place, 15 camera angles, and 109 numbers on what is unseen, badly seen
  or covered by stray geometry in it, and how much of that the candidate fixes.
- 72 numbers on the candidate and on the texture of the context images are the same for all 14 queries. They have an encoder
  of their own with more dropout, because the candidates of a view set share many of them, and the network could learn view
  sets by heart.
The queries then read the image tokens as in Perceiver14V2. The tokens keep the real colors and edges of their patches.
"""
from torch import Tensor, nn
import torch

from src.data.shape_numbers import OVERALL_NUMBERS, SHAPE_NUMBERS
from src.models.perceiver14 import ANGLE_NUMBERS, CENTER_BANDS, view_angles
from src.models.perceiver14 import LOOKS as PATCH_LOOKS
from src.models.perceiver14v2 import QUANTILES, QuantileEncoding, SurfacePerceiver


class NumberEncoder(nn.Module):
    """Numbers as they are and in quantile ranges, so that small and large values can be treated differently."""

    def __init__(self, numbers: int, extra: int, dim: int, dropout: float):
        """extra: width of an input that is already encoded."""
        super().__init__()
        self.register_buffer("mean", torch.zeros(numbers))  # fit() sets them.
        self.register_buffer("std", torch.ones(numbers))
        self.pieces = QuantileEncoding(numbers, QUANTILES)
        self.layers = nn.Sequential(nn.Linear(extra + numbers * (1 + QUANTILES), dim), nn.LayerNorm(dim), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(dim, dim))

    @torch.no_grad()
    def fit(self, numbers: Tensor):
        self.mean.copy_(numbers.mean(dim=0))
        self.std.copy_(numbers.std(dim=0).clamp(min=1e-6))
        self.pieces.fit(numbers)

    def forward(self, numbers: Tensor, *extra: Tensor) -> Tensor:
        scaled = ((numbers - self.mean) / self.std).clamp(-8, 8)
        return self.layers(torch.cat((*extra, scaled, self.pieces(numbers)), dim=-1))


class ShapeQueries(nn.Module):
    """[candidate,14,dim] from the encoded place of every test view, its numbers, and those of the candidate."""

    def __init__(self, place: int, dim: int, dropout: float):
        super().__init__()
        self.of_view = NumberEncoder(ANGLE_NUMBERS + SHAPE_NUMBERS, place, dim, dropout)
        self.of_candidate = NumberEncoder(OVERALL_NUMBERS, 0, dim, 2 * dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, place: Tensor, of_view: Tensor, of_candidate: Tensor) -> Tensor:
        return self.norm(self.of_view(of_view, place) + self.of_candidate(of_candidate)[:, None])


class TwoShapeNet(SurfacePerceiver):
    """See the module. Weight names match the runs under runs/two-shape-net, so their weights load into a model with the same
    sizes."""

    looks = "looks"

    def __init__(self, feature_dim: int, dim: int = 128, dropout: float = 0.2, **sizes):
        """sizes: see SurfacePerceiver."""
        place = 3 * (1 + 2 * CENTER_BANDS)
        super().__init__(feature_dim, PATCH_LOOKS, place, dim=dim, dropout=dropout, **sizes)
        self.place = ShapeQueries(place, dim, dropout)

    @staticmethod
    def view_numbers(batch: dict) -> Tensor:
        return torch.cat((view_angles(batch), batch["shape"]), dim=-1)

    def fit_quantiles(self, batches):
        of_views, of_candidates = zip(*((self.view_numbers(batch), batch["overall"]) for batch in batches))
        self.place.of_view.fit(torch.cat(of_views).flatten(0, 1))
        self.place.of_candidate.fit(torch.cat(of_candidates))

    def make_queries(self, centers: Tensor, batch: dict) -> Tensor:
        return self.place(centers, self.view_numbers(batch), batch["overall"])
