"""Numbers for every pair of a candidate and a test view: what the test view sees of the surface, how badly the context
views cover that, and what the candidate would add.

The surface budget (budget_numbers) counts the same in four currencies. How much an error costs depends on the surface: a
wrong black patch on the black background costs nothing, a wrong bright one a lot, a wrong uniform one little. So every sum
exists with four costs per surface point: 1, squared brightness, contrast to the mean color of the object, and edges. The
last three are decoded from the DINOv2 tokens of the context views by a linear layer, fitted once to the training images.
"""
import math

from torch import Tensor
from torch.nn import functional as F
import torch

from src.utils.surface import CELL, Surface, project

TESTS = 14
VIEW_NUMBERS = 12           # surface_numbers()
LOOKS = 5                   # What the decoder gives for a patch: mean R, G, B, edges, squared brightness.
COSTS = 4                   # 1, squared brightness, contrast, edges.
STATIC, CHANGE = 6, 6       # Sums that are the same for all candidates, and sums that depend on the candidate.
STEPS = (15, 30, 45, 60)    # Limits in degrees between the best view of a point and the test view.
SOFT = 0.35                 # Radians after which most of the use of a view is gone.
BUDGET_NUMBERS = COSTS * (STATIC + CHANGE) + COSTS * 3 + 2 * (len(STEPS) + 1) + 4


def surface_numbers(surface: Surface, confidence: Tensor, views: int) -> Tensor:
    """[candidate,14,VIEW_NUMBERS]. The cameras of the surface are the context views, 14 test views and the candidates.

    Every point has two sides: the front, and the back, which stands for the unseen surface that must be there. These are
    averages over the sides that the test view sees, weighted by how straight it sees them, unless noted.
    """
    count = len(surface.points)  # 0 for see-through objects without any depth
    context, tests, candidates = surface.straight.split((views, TESTS, len(surface.cameras) - views - TESTS))
    best = torch.cat((context, torch.zeros_like(context[:1]))).topk(2, dim=0).values
    first, second = best
    weights = tests / tests.sum(dim=1, keepdim=True).clamp(min=1e-4)
    front, back = weights[:, :count], weights[:, count:]
    new, stereo = F.relu(candidates - first), F.relu(candidates - second)

    def of_test(values):
        return values[None].expand(len(candidates), TESTS)

    def of_candidate(values):
        return values[:, None].expand(len(candidates), TESTS)

    return torch.stack((
        of_test(tests.sum(dim=1) / max(count, 1)),                        # Surface the test view sees, both sides
        of_candidate(candidates.sum(dim=1) / max(count, 1)),              # ... the candidate sees
        of_test(surface.holes[views:views + TESTS]),                      # Part of the image that looks at a hole
        of_candidate(surface.holes[views + TESTS:]),
        candidates[:, count:] @ back.T,                                   # How well the candidate sees the holes
        of_test(weights @ (1 - first)),                                   # How badly the best context view sees it
        of_test(weights @ (1 - second)),                                  # ... the second best
        new @ weights.T,                                                  # How much better the candidate sees it
        stereo @ weights.T,
        candidates @ weights.T,
        of_candidate(new.sum(dim=1) / max(count, 1)),                     # The same for the whole surface
        of_test(front @ confidence / front.sum(dim=1).clamp(min=1e-4)),   # Log confidence of the front sides
    ), dim=-1)


def fit_decoder(tokens: Tensor, looks: Tensor, strength: float = 100.0) -> tuple[Tensor, Tensor, Tensor]:
    """Ridge regression from tokens [N,C] to looks [N,LOOKS]: mean and scale of the tokens, and the weights."""
    mean, std = tokens.mean(dim=0), tokens.std(dim=0).clamp(min=1e-6)
    x = torch.cat(((tokens - mean) / std, tokens.new_ones(len(tokens), 1)), dim=1).double()
    gram = x.T @ x + strength * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    return mean, std, torch.linalg.solve(gram, x.T @ looks.double()).float()


def decode_looks(tokens: Tensor, decoder: tuple[Tensor, Tensor, Tensor]) -> Tensor:
    mean, std, weights = decoder
    return ((tokens - mean) / std) @ weights[:-1] + weights[-1]


def point_costs(points: Tensor, straight: Tensor, looks: Tensor, there: Tensor, cameras: Tensor, focal: float) -> Tensor:
    """[COSTS,point]. Points that no context view sees get the mean of the others.

    straight: [view,point], how straight each context view sees a point. looks: [view,patch,LOOKS], and there: [view,patch],
    the patches that show the object.
    """
    index = project(points, cameras, focal, math.isqrt(looks.shape[1]))[0]
    weight = straight * there.gather(1, index)
    values = looks.gather(1, index[..., None].expand(-1, -1, LOOKS))
    total = weight.sum(dim=0)
    values = (values * weight[..., None]).sum(dim=0) / total.clamp(min=1e-4)[:, None]
    known = total > 1e-3
    middle = values[known].mean(dim=0) if known.any() else looks[there].mean(dim=0)
    values = torch.where(known[:, None], values, middle)
    contrast = (values[:, :3] - middle[:3]).square().mean(dim=1)
    typical = contrast[known].mean() if known.any() else contrast.new_zeros(())
    return torch.stack((torch.ones_like(contrast), values[:, 4].clamp(min=0),
                        torch.where(known, contrast, typical), values[:, 3].clamp(min=0)))


def budget_numbers(points: Tensor, straight: Tensor, costs: Tensor, cameras: Tensor, views: int, focal: float) -> Tensor:
    """[candidate,14,BUDGET_NUMBERS]. The cameras are the context views, 14 test views and the candidates.

    straight: [camera,point], cosine at which a camera sees a point, 0 if it doesn't. costs: [COSTS,point].
    """
    toward = F.normalize(cameras[:, None, :3, 3] - points[None], dim=-1)
    distance = (cameras[views:views + TESTS, None, :3, 3] - points[None]).square().sum(dim=-1)
    context, tests, candidates = toward[:views], toward[views:views + TESTS], toward[views + TESTS:]
    seen, sees = straight[:views] > 0, straight[views + TESTS:] > 0
    area = straight[views:views + TESTS] * (CELL * focal) ** 2 / distance  # Share of the test view that a point fills

    def angles(a, b):
        return torch.einsum("apd,bpd->abp", a, b).clamp(-1 + 1e-6, 1 - 1e-6).acos()

    # Angles between the two best context views of a point and the test view, [test view, point], before and after
    # the candidate joins them. Views that don't see the point count as opposite.
    near = angles(tests, context).masked_fill(~seen[None], math.pi)
    near = torch.cat((near, torch.full_like(near[:, :2], math.pi)), dim=1).topk(2, dim=1, largest=False).values
    first, second = near.unbind(dim=1)
    new = angles(candidates, tests).masked_fill(~sees[:, None], math.pi)  # [candidate, test view, point]
    first_after, second_after = torch.minimum(first, new), torch.minimum(torch.maximum(first, new), second)

    def linear(angle):
        return angle / math.pi

    def soft(angle):
        return 1 - (-angle / SOFT).exp()

    count = seen.sum(dim=0)
    unseen, single = count == 0, count == 1
    static = torch.stack((torch.ones_like(first), unseen.expand_as(first), single.expand_as(first),
                          linear(first), soft(first), soft(second)))
    change = torch.stack(((sees & unseen)[:, None].expand_as(new), (sees & single)[:, None].expand_as(new),
                          linear(first - first_after), soft(first) - soft(first_after),
                          soft(second) - soft(second_after), sees[:, None].expand_as(new)))
    before = torch.einsum("wqp,qp,kp->qwk", static, area, costs)
    gained = torch.einsum("wmqp,qp,kp->mqwk", change, area, costs)

    def rate(part, whole):
        """The share of the error that goes away, on the log scale of a gain in dB."""
        return -(1 - (part / whole.clamp(min=1e-6)).clamp(0, 0.98)).log()

    ratios = torch.cat((rate(gained[:, :, 0], before[:, 1] + 0.05 * before[:, 0]),
                        rate(gained[:, :, 3], before[:, 4]), rate(gained[:, :, 4], before[:, 5])), dim=-1)
    size = area.sum(dim=-1).clamp(min=1e-6)
    limits = torch.tensor([0, *STEPS, 180.1], device=points.device) * math.pi / 180

    def shares(angle):
        """How the visible surface spreads over the angles to its best view."""
        return torch.stack([((angle >= low) & (angle < high)).float().mul(area).sum(dim=-1) / size
                            for low, high in zip(limits[:-1], limits[1:])], dim=-1)

    def mean(values):
        return values.float().sum(dim=1) / max(len(points), 1)

    def root(values):  # The sums span several orders of magnitude.
        return values.clamp(min=0).sqrt()

    def same(values):
        return values[None].expand(len(candidates), *values.shape)

    whole = torch.stack((mean(sees), mean(sees & unseen), mean(sees * costs[1]),
                         (first_after * area).sum(dim=-1).mean(dim=1)), dim=-1)
    return torch.cat((same(root(before).flatten(1)), root(gained).flatten(2), ratios, same(shares(first)),
                      shares(first_after), whole[:, None].expand(-1, TESTS, -1)), dim=-1)
