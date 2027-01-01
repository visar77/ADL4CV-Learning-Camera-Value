"""Perceiver14V2: Perceiver14 whose tokens are surface points from VGGT depth maps.

Three things replace the color numbers of the patches and the visual hull:
- Every token is a point on the surface. Its position and normal join the camera ray, and the attention bias knows whether
  the test view and the candidate really see it.
- Every query gets numbers on the visible, unseen and badly covered surface of its test view (src/data/surface_numbers.py),
  and starts with the mean of the tokens that its test view sees and of those that the candidate sees.
- The DINOv2 tokens come from an early and the last block. The early one still holds the color and brightness that the last
  one has mostly lost.
"""
import math

from torch import Tensor, nn
from torch.nn import functional as F
import torch

from src.data.surface_numbers import BUDGET_NUMBERS, LOOKS, VIEW_NUMBERS
from src.models.perceiver14 import (ANGLE_NUMBERS, BANDS, CENTER_BANDS, TESTS, ViewGainPerceiver, candidate_rays,
                                    fourier_encode, view_angles, world_rays)

TOKEN_NUMBERS = 8  # Of a token's depth and visibility, see src/data/perceiver14v2.py
QUANTILES = 12     # Ranges in which every number of a query is encoded


class QuantileEncoding(nn.Module):
    """Piecewise linear encoding of numbers in quantile ranges (Gorishniy et al. 2022). A linear layer on top can treat
    every range of a number differently, which trees do well and networks learn slowly."""

    def __init__(self, numbers: int, ranges: int):
        super().__init__()
        self.register_buffer("edges", torch.zeros(numbers, ranges + 1))  # fit() sets them.

    @torch.no_grad()
    def fit(self, numbers: Tensor):
        at = torch.linspace(0, 1, self.edges.shape[1], device=numbers.device)
        self.edges.copy_(torch.quantile(numbers.float(), at, dim=0).T)

    def forward(self, numbers: Tensor) -> Tensor:
        low, high = self.edges[:, :-1], self.edges[:, 1:]
        return ((numbers[..., None] - low) / (high - low).clamp(min=1e-4)).clamp(0, 1).flatten(-2)


class SurfacePerceiver(ViewGainPerceiver):
    """What Perceiver14V2 and TwoShapeNet share: tokens that are surface points, and queries that start with what their test
    view and the candidate see of them. A subclass makes the queries. Call its fit_quantiles() once before the training.

    In training, half of the scenes are mirrored, every scene is turned around the vertical axis at random, so that the
    network can't recognize the camera layouts, and some DINOv2 channels are removed (channel_dropout).
    """

    looks: str  # Key of the batch with the colors and edges of the tokens

    def __init__(self, feature_dim: int, looks: int, query: int, dim: int = 128, depth: int = 2, heads: int = 4,
                 latents: int = 16, context_layers: int = 1, dropout: float = 0.2, token_dropout: float = 0.3,
                 channel_dropout: float = 0.2, max_gain: float = 8.0, rays: bool = True):
        """looks: numbers in batch[self.looks]. query: width of the input of self.place. rays: whether a token knows the
        ray of its camera, and so the exact pose of that camera."""
        place = (9 if rays else 3) * (1 + 2 * BANDS) + 3  # Ray and point in Fourier bands, and the normal
        super().__init__(token=feature_dim + TOKEN_NUMBERS + looks, world=place + 2, ray=place + 4, query=query, pair=5,
                         dim=dim, depth=depth, heads=heads, latents=latents, context_layers=context_layers,
                         dropout=dropout, token_dropout=token_dropout, max_gain=max_gain)
        self.channel_dropout, self.rays = channel_dropout, rays
        self.glance = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim))

    def fit_quantiles(self, batches):
        """batches: training batches, a sample of them is enough."""
        raise NotImplementedError

    def make_queries(self, centers: Tensor, batch: dict) -> Tensor:
        """[candidate,14,dim]. centers: the encoded centers of the test cameras in the frame of the candidate."""
        raise NotImplementedError

    def forward(self, batch: dict) -> Tensor:
        """Bin logits [candidate,14,BINS]."""
        sets, T = batch["tokens"].shape[:2]
        M = len(batch["cand"]) // sets
        tests, candidate, radius = batch["tests"], batch["cand"], batch["radius"]

        def expand(values):
            return values.repeat_interleave(M, 0)

        # Tokens and attention between them in the world, once per view set
        tokens = batch["tokens"]
        side = torch.ones(sets, 1, 1, device=tokens.device)  # -1: this scene is mirrored.
        if self.training:
            tokens = tokens * F.dropout(torch.ones_like(tokens[:, :1]), self.channel_dropout)
            side = 1 - 2.0 * (torch.rand_like(side) < 0.5)
        one = torch.ones_like(side)
        tokens = self.feat_proj(torch.cat((tokens, batch["numbers"], batch[self.looks]), dim=-1))
        few = (1 / batch["valid"][::M].float().sum(dim=1).clamp(min=1))[:, None, None].expand(sets, T, 1)
        directions, moments = world_rays(batch)
        mirror = torch.cat((one, side, one), dim=-1)  # y -> -y. A moment also changes its sign.
        world = [batch["point"] * mirror, batch["normal"] * mirror]
        if self.rays:
            world = [directions * mirror, moments * mirror * side, *world]
        if self.training:
            angle = 2 * math.pi * torch.rand(sets, device=tokens.device)
            cos, sin, zero = angle.cos(), angle.sin(), torch.zeros_like(angle)
            turn = torch.stack((cos, -sin, zero, sin, cos, zero, zero, zero, zero + 1), dim=-1).view(sets, 3, 3)
            world = [values @ turn for values in world]
        places = fourier_encode(torch.cat(world[:-1], dim=-1), BANDS)
        tokens = self.share_context(tokens, torch.cat((places, world[-1], batch["area"], few), dim=-1), batch["pad"])

        # The same tokens as seen from every candidate
        mirror = expand(torch.cat((side, one, one), dim=-1))  # In the frame of a camera x -> -x.
        rotation = candidate[:, :3, :3]  # Row vectors times this are in the frame of the candidate.
        near = [expand(batch["point"]) @ rotation * mirror]  # The point relative to the object center, not the camera
        if self.rays:
            ray, moment = candidate_rays(batch)
            near = [ray * mirror, moment * mirror * expand(side), *near]
        view = expand(batch["view"])
        source = F.normalize(batch["src"][:, :, :3, 3], dim=-1)
        to_candidate = torch.einsum("bi,bni->bn", F.normalize(candidate[:, :3, 3], dim=-1), source).gather(1, view)
        places = torch.cat((fourier_encode(torch.cat(near, dim=-1), BANDS), expand(batch["normal"]) @ rotation * mirror,
                            to_candidate[..., None], batch["by_candidate"][..., None], expand(batch["area"]),
                            expand(few)), dim=-1)

        # One query per test view
        centers = (tests * radius - candidate[:, None, :3, 3]) @ rotation / radius * mirror
        queries = self.make_queries(fourier_encode(centers, CENTER_BANDS), batch)
        queries = queries + self.glance(torch.cat(self._first_look(batch, tokens, sets, M), dim=-1))

        to_test = torch.einsum("bni,ti->btn", source, tests).gather(2, view[:, None].expand(-1, TESTS, -1))
        along_test = -torch.einsum("bti,qi->bqt", directions, tests)
        pairs = torch.stack((to_test, to_candidate[:, None].expand_as(to_test), expand(along_test),
                             expand(batch["by_test"].transpose(1, 2)),
                             batch["by_candidate"][:, None].expand_as(to_test)), dim=-1)
        return self.output(self.read(tokens, places, batch["pad"], queries, pairs), batch)

    @staticmethod
    def _first_look(batch: dict, tokens: Tensor, sets: int, M: int) -> tuple[Tensor, Tensor]:
        """Means [candidate,14,dim] of the tokens that a test view sees, and of those that the candidate sees."""
        here = ~batch["pad"][:, None]

        def mean(straight):  # [set, camera, token]
            weights = (straight + 1e-3) * here
            return (weights / weights.sum(dim=-1, keepdim=True)).to(tokens.dtype) @ tokens

        of_tests = mean(batch["by_test"].transpose(1, 2)).repeat_interleave(M, 0)
        of_candidates = mean(batch["by_candidate"].unflatten(0, (sets, M))).flatten(0, 1)
        return of_tests, of_candidates[:, None].expand(-1, TESTS, -1)


class Perceiver14V2(SurfacePerceiver):
    """See the module. Weight names match the runs under runs/perceiver-14view, so their weights load into a model with the
    same sizes."""

    looks = "decoded"

    def __init__(self, feature_dim: int, **sizes):
        """sizes: see SurfacePerceiver."""
        numbers = ANGLE_NUMBERS + VIEW_NUMBERS + BUDGET_NUMBERS
        super().__init__(feature_dim, LOOKS, 3 * (1 + 2 * CENTER_BANDS) + numbers * (1 + QUANTILES), **sizes)
        self.pieces = QuantileEncoding(numbers, QUANTILES)

    @staticmethod
    def query_numbers(batch: dict) -> Tensor:
        return torch.cat((view_angles(batch), batch["surface"]), dim=-1)

    def fit_quantiles(self, batches):
        self.pieces.fit(torch.cat([self.query_numbers(batch) for batch in batches]).flatten(0, 1))

    def make_queries(self, centers: Tensor, batch: dict) -> Tensor:
        numbers = self.query_numbers(batch)
        return self.place(torch.cat((centers, numbers, self.pieces(numbers)), dim=-1))
