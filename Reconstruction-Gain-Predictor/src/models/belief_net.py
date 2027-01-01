"""BeliefNet: what the cameras know about every point of the object, with and without the candidate.

Every point on the surface, and every loose point where stray geometry can survive, holds two Gaussian beliefs:
- about its color as a function of the viewing direction, over 16 spherical harmonics,
- about its position. A camera tells nothing about the position along its line of sight.
A camera that sees the point is a measurement, and the candidate is one more. What it changes follows in closed form from its
pose, without its image. The network learns the prior of every point, the noise of the measurements, and what an error there
costs in the image. Summed up over the points that a test view sees, this gives the error without and with the candidate,
and from their ratio a first gain. A transformer over the 14 test views corrects it with the numbers of src/data/belief_net.py
and predicts a distribution.
"""
import math

from torch import Tensor, nn
from torch.nn import functional as F
import torch

from src.data.belief_net import AMOUNTS, EVIDENCE, LOOKS, LOOSE, POINTS, RESIDUALS, SET_GROUPS, VIEW_GROUPS
from src.models.losses import listnet_loss
from src.models.perceiver14 import (BINS, CALIBRATION, MEAN_WEIGHT, MIN_GAIN, TESTS, ViewGainPerceiver, gain_tiers,
                                    hl_gauss_loss, symexp, symlog, tier_log_probs)
from src.models.two_shape_net import NumberEncoder
from src.utils.geometry import DEGREE, harmonics

ALL = POINTS + LOOSE
SCORE_WEIGHT = 0.05     # Of the losses on the PSNR and SSIM of the test views
RATIO_FLOOR = 0.05      # dB, keeps the logarithm of tiny gains finite
RATIO_TEMPERATURE = 0.4  # Of the ranking loss
CHUNK = 800             # View sets at most that fit() looks at. torch.quantile() can't take many more.


def layers(width: int, hidden: int, output: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, output))


def inverse3(matrix: Tensor) -> Tensor:
    """Inverse of symmetric matrices [...,3,3]."""
    x, y, z = matrix.unbind(dim=-2)
    columns = torch.stack((torch.linalg.cross(y, z), torch.linalg.cross(z, x), torch.linalg.cross(x, y)), dim=-1)
    return columns / (x * torch.linalg.cross(y, z)).sum(dim=-1)[..., None, None]


def across(directions: Tensor) -> Tensor:
    """[...,3,3]: projections onto the image planes of cameras in these directions."""
    return torch.eye(3, device=directions.device) - directions[..., None] * directions[..., None, :]


def log(values: Tensor) -> Tensor:
    return (values + 0.03).log()


class Points:
    """The points that a step uses, and how the cameras see them: context views, test views and candidates."""

    def __init__(self, batch: dict, keep: Tensor):
        """keep: [point], those on the surface first."""
        self.keep, self.N = keep, batch["valid"].shape[1]
        self.M, self.surface = batch["sees"].shape[1] - self.N - TESTS, keep < POINTS
        self.count = int(self.surface.sum())  # Of the points on the surface
        points, loose = batch["points"][:, keep], keep[self.count:] - POINTS
        self.evidence, self.amounts = batch["evidence"][:, keep], batch["amounts"]
        self.toward = F.normalize(batch["centers"][:, :, None] - points[:, None], dim=-1)  # [set,camera,point,3]
        normals = batch["outward"][:, keep[:self.count]]
        straight = torch.einsum("scei,sei->sce", self.toward[:, :, :self.count], normals).clamp(min=0)
        self.straight = F.pad(straight, (0, len(loose)), value=1.0)
        sees = batch["sees"][:, :, keep]
        self.sees = torch.cat((sees[:, :self.N] * batch["valid"][:, :, None], sees[:, self.N:]), dim=1)
        self.seen = self.context(self.sees).sum(dim=1)  # [set,point]

        def of_loose(values):  # [set,camera,loose point] -> [set,point,camera], 0 on the surface
            return F.pad(values[:, :, loose].float(), (self.count, 0)).transpose(1, 2)

        behind = batch["behind"]
        self.object_behind = of_loose(self.tests(behind))
        self.empty_behind = of_loose(~self.candidates(behind))
        self.brightness = of_loose(batch["brightness"] * ~self.tests(behind))  # In front of the empty background

    def context(self, values: Tensor) -> Tensor:
        return values[:, :self.N]

    def tests(self, values: Tensor) -> Tensor:
        return values[:, self.N:self.N + TESTS]

    def candidates(self, values: Tensor) -> Tensor:
        return values[:, self.N + TESTS:]


class Belief(nn.Module):
    """Errors in the test views, [set,14,2 * kinds] without and [set,candidate,14,2 * kinds] with the candidate, for surface and
    loose points apart. The kinds are the color beliefs, the position beliefs and the learned errors (field)."""

    def __init__(self, colors: int, positions: int, learned: int, pooled: int, token: int = 12, hidden: int = 48,
                 evidence_dropout: float = 0.2):
        super().__init__()
        self.H, self.R, self.evidence_dropout = colors, positions, evidence_dropout
        both, width = colors + positions, EVIDENCE + AMOUNTS + 3
        self.kinds = both + learned
        self.net = layers(width, hidden, colors * 5 + positions * 2 + 1)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.see = nn.Sequential(nn.Linear(width, 48), nn.LayerNorm(48), nn.GELU(), nn.Linear(48, pooled))
        self.token = layers(width, hidden, token)
        self.field = nn.ModuleList(layers(both + 4 + token + 1 + AMOUNTS, 32, learned) for _ in range(2))

        def spread(low, high, count):
            return torch.linspace(math.log(low), math.log(high), count)

        # Logs of: prior variance of the degrees 1 to 3 relative to degree 0, noise, prior certainty of the position
        self.prior = nn.Parameter(torch.stack((spread(0.02, 0.3, colors),) * 3, dim=-1))
        self.noise = nn.Parameter(spread(0.1, 1.0, colors))
        self.anchor = nn.Parameter(spread(0.05, 0.5, positions))
        self.slant = nn.Parameter(torch.zeros(2, both))         # How much less a slanted view tells
        self.glow = nn.Parameter(torch.full((both,), -1.0))     # Cost of a loose point in front of the background
        self.wipe = nn.Parameter(torch.zeros(both))             # How surely a candidate removes a loose point
        self.trust = nn.Parameter(torch.full((both,), 0.5))     # How much the measured residuals say about the cost
        self.register_buffer("mean", torch.zeros(EVIDENCE + AMOUNTS))  # fit() sets them.
        self.register_buffer("std", torch.ones(EVIDENCE + AMOUNTS))

    @staticmethod
    def numbers(evidence: Tensor, amounts: Tensor) -> Tensor:
        amounts = amounts.clamp(min=1e-6).log()
        return torch.cat((evidence, amounts[:, None].expand(-1, evidence.shape[1], -1)), dim=-1)

    def fit(self, evidence: Tensor, amounts: Tensor):
        values = self.numbers(evidence, amounts).flatten(0, 1)
        self.mean.copy_(values.mean(dim=0))
        self.std.copy_(values.std(dim=0).clamp(min=1e-3))

    def describe(self, points: Points) -> Tensor:
        """[set,point,number]: inputs of the networks that look at single points."""
        numbers = ((self.numbers(points.evidence, points.amounts) - self.mean) / self.std).clamp(-6, 6)
        if self.training:
            sets, more = len(numbers), EVIDENCE - LOOKS
            kept = F.dropout(numbers.new_ones(sets, 1, more), self.evidence_dropout)
            numbers = torch.cat((numbers[..., :LOOKS], numbers[..., LOOKS:EVIDENCE] * kept, numbers[..., EVIDENCE:]), dim=-1)
        best = points.context(points.sees).amax(dim=1)
        return torch.cat((numbers, points.surface.float().expand(len(numbers), -1)[..., None], log(points.seen)[..., None],
                          best[..., None]), dim=-1)

    def color_beliefs(self, points: Points, weights: Tensor, prior: Tensor, noise: Tensor) -> tuple[Tensor, Tensor]:
        """Variance of the color in the test views [set,point,H,14], and with the candidate [set,point,H,candidate,14].

        weights: [set,camera,point,H]. prior: [set,point,H,16], roots. noise: [set,point,H].
        """
        f = harmonics(points.toward)[:, :, :, None] * prior[:, None]  # [set,camera,point,H,16]
        weights = weights / noise[:, None]
        information = torch.einsum("sceh,scehi,scehj->sehij", points.context(weights), points.context(f), points.context(f))
        root = torch.linalg.cholesky(torch.eye(16, device=f.device) + information)
        z = torch.linalg.solve_triangular(root, f[:, points.N:].permute(0, 2, 3, 4, 1), upper=False)
        of_test, of_candidate = z[..., :TESTS], z[..., TESTS:]
        before, shared = of_test.square().sum(dim=-2), of_candidate.mT @ of_test
        own, w = of_candidate.square().sum(dim=-2), points.candidates(weights).permute(0, 2, 3, 1)
        return before, before[..., None, :] - shared.square() * (w / (1 + w * own))[..., None]  # Sherman-Morrison

    def position_beliefs(self, points: Points, weights: Tensor, anchor: Tensor) -> tuple[Tensor, Tensor]:
        """Variance of the position in the images of the test views, as in color_beliefs(). anchor: [set,point,R]."""
        planes = across(points.toward)  # [set,camera,point,3,3]
        before = torch.einsum("scer,sceij->serij", points.context(weights), points.context(planes))
        before = before + anchor[..., None, None] * torch.eye(3, device=anchor.device)
        new = points.candidates(weights)[..., None, None] * points.candidates(planes)[:, :, :, None]
        after = before[:, :, :, None] + new.permute(0, 2, 3, 1, 4, 5)
        planes = points.tests(planes)
        return (torch.einsum("steij,serij->sert", planes, inverse3(before)),
                torch.einsum("steij,sercij->serct", planes, inverse3(after)))

    def learned_errors(self, points: Points, info: Tensor, before: Tensor, after: Tensor) -> tuple[Tensor, Tensor]:
        """Errors [set,point,learned,14] and [set,point,learned,candidate,14] that a small network reads off the beliefs. It is
        the same network without and with the candidate."""
        scales, M = info[..., EVIDENCE:EVIDENCE + AMOUNTS], points.M
        of_test = torch.where(points.surface[:, None], points.tests(points.straight).transpose(1, 2), points.object_behind)
        same = torch.cat((self.token(info)[:, :, None].expand(-1, -1, TESTS, -1), of_test[..., None],
                          scales[:, :, None].expand(-1, -1, TESTS, -1)), dim=-1)

        def network(values):
            surface, loose = values.split((points.count, values.shape[1] - points.count), dim=1)
            return F.softplus(torch.cat((self.field[0](surface), self.field[1](loose)), dim=1))

        steep = points.sees * points.straight
        sees, steep_sum = points.candidates(points.sees).transpose(1, 2), points.context(steep).sum(dim=1)
        nothing = torch.zeros_like(points.seen)
        who = torch.stack((log(points.seen), log(steep_sum), nothing, nothing), dim=-1)
        first = network(torch.cat((log(before).transpose(2, 3), who[:, :, None].expand(-1, -1, TESTS, -1), same), dim=-1))
        loose = (~points.surface).float()[None, :, None] * sees
        who = torch.stack((log(points.seen[..., None] + sees), log(steep_sum[..., None] + points.candidates(steep).transpose(1, 2)),
                           loose * points.empty_behind, loose * (1 - points.empty_behind)), dim=-1)
        second = network(torch.cat((log(after.clamp(min=0)).permute(0, 1, 3, 4, 2), who[:, :, :, None].expand(-1, -1, -1, TESTS, -1),
                                    same[:, :, None].expand(-1, -1, M, -1, -1)), dim=-1))
        return first.transpose(2, 3), second.permute(0, 1, 4, 2, 3)

    def read_points(self, points: Points, info: Tensor, unsure: Tensor) -> Tensor:
        """[set,candidate,14,7 * pooled]: means of the points that the test view, the candidate or both see.
        unsure: [set,point]."""
        tokens, steep = self.see(info), points.sees * points.straight
        test, candidate, surface = points.tests(steep), points.candidates(steep), points.surface.float()

        def mean(weights):
            return weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-3) @ tokens

        def for_all(values, dim):
            return values.unsqueeze(dim).expand(-1, points.M, TESTS, -1)

        whole = torch.cat((mean((unsure * surface)[:, None]), tokens.mean(dim=1, keepdim=True)), dim=-1)
        both = torch.einsum("ste,sce->scte", test, candidate)
        return torch.cat((
            for_all(mean(test * surface), 1), for_all(mean(test * (1 - surface)), 1), for_all(mean(candidate * surface), 2),
            for_all(mean(candidate * unsure[:, None]), 2), for_all(whole, 1),
            mean(both.flatten(1, 2)).unflatten(1, (points.M, TESTS))), dim=-1)

    def forward(self, points: Points) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Errors without and with the candidate, errors [set,14,2] that no camera changes, and read_points()."""
        info, H, R = self.describe(points), self.H, self.R
        color, position, rest = self.net(info).clamp(-5, 5).split((H * 5, R * 2, 1), dim=-1)
        color, position = color.unflatten(-1, (H, 5)), position.unflatten(-1, (R, 2))
        prior = torch.cat((torch.ones_like(color[..., :1]), (self.prior + color[..., :3]).exp()), dim=-1)
        prior = prior[..., DEGREE.to(prior.device)].sqrt()
        # The ratio of measured and expected error says how much worse a point is than the beliefs claim.
        measured = points.evidence[..., EVIDENCE - RESIDUALS + 1, None]
        price = (torch.cat((color[..., 4], position[..., 1]), dim=-1) + measured * self.trust).exp()[..., None]

        slant = self.slant.sigmoid()[(~points.surface).long()]  # [point,H + R]
        weights = points.sees[..., None] * (points.straight[..., None] + 1e-3) ** slant
        colors = self.color_beliefs(points, weights[..., :H], prior, (self.noise + color[..., 3]).exp())
        positions = self.position_beliefs(points, weights[..., H:], (self.anchor + position[..., 0]).exp())
        before, after = (torch.cat(pair, dim=2) for pair in zip(colors, positions))
        learned = self.learned_errors(points, info, before, after)

        # A candidate that sees a loose point in front of the empty background removes it.
        removed = (points.empty_behind * points.candidates(points.sees).transpose(1, 2))[:, :, None, :, None]
        stays = 1 - removed * self.wipe.sigmoid()[:, None, None]
        glow = points.brightness[:, :, None] * self.glow.exp()[:, None]
        before = torch.cat((before * price + glow, learned[0]), dim=2)
        after = torch.cat(((after.clamp(min=1e-7) * price[..., None] + glow[..., None, :]) * stays, learned[1]), dim=2)

        # Every point counts by its area in the test view. The kept points stand for all of their kind.
        steep = points.tests(points.sees * points.straight)
        area = torch.where(points.surface, points.amounts[:, :1], 20 * points.amounts[:, 1:2])[:, None]
        kind = torch.stack((points.surface, ~points.surface)).float()
        stands_for = torch.tensor([[POINTS], [LOOSE]], device=kind.device) / kind.sum(dim=1, keepdim=True).clamp(min=1)
        area = torch.einsum("ste,pe->step", steep * area, kind * stands_for)
        fixed = torch.einsum("step,se->stp", area, rest[..., 0].exp())
        before = torch.einsum("step,sekt->stpk", area, before).flatten(2)
        after = torch.einsum("step,sekct->sctpk", area, after).flatten(3).clamp(min=1e-7)
        return before, after, fixed, self.read_points(points, info, colors[0].mean(dim=(2, 3)))


class Groups(nn.Module):
    """Sum of one NumberEncoder for every group of numbers."""

    def __init__(self, sizes: tuple[int, ...], dim: int, dropout: float):
        super().__init__()
        self.sizes, self.e = sizes, nn.ModuleList(NumberEncoder(size, 0, dim, dropout) for size in sizes)

    def fit(self, numbers: Tensor):
        for encoder, values in zip(self.e, numbers.split(self.sizes, dim=-1)):
            encoder.fit(values)

    def forward(self, numbers: Tensor) -> Tensor:
        return sum(encoder(values) for encoder, values in zip(self.e, numbers.split(self.sizes, dim=-1)))


class TestViewBlock(nn.Module):
    """Attention between the 14 test views of one candidate. Candidates don't see each other."""

    def __init__(self, dim: int, dropout: float, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.o = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.f = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.d = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        query, key, value = self.qkv(self.n1(x)).unflatten(-1, (3, self.heads, -1)).permute(3, 0, 1, 4, 2, 5)
        x = x + self.d(self.o(F.scaled_dot_product_attention(query, key, value).transpose(2, 3).flatten(3)))
        return x + self.d(self.f(self.n2(x)))


class BeliefNet(nn.Module):
    # Weights that need a learning rate of their own to move at all
    own_rate = ("theta", "width", "price", "floor", "stay", *(f"belief.{name}" for name in (
        "prior", "noise", "anchor", "slant", "glow", "wipe", "trust")))

    def __init__(self, dim: int = 128, depth: int = 2, dropout: float = 0.15, colors: int = 4, positions: int = 2,
                 learned: int = 8, pooled: int = 32, kept: float = 0.5, max_gain: float = 8.0):
        """depth: blocks over the test views. colors, positions, learned: errors per point, see Belief. pooled: width of the
        means over the points. kept: share of the points in a training step."""
        super().__init__()
        self.kept, kinds = kept, 2 * (colors + positions + learned)
        self.view, self.whole = Groups(VIEW_GROUPS, dim, dropout), Groups(SET_GROUPS, dim, 2 * dropout)
        self.belief = Belief(colors, positions, learned, pooled)
        # Logs of what the errors cost in the squared error and in 1 - SSIM, and of errors that are always there
        self.price, self.floor = nn.Parameter(torch.full((2, kinds), -4.0)), nn.Parameter(torch.tensor([-7.0, -5.0]))
        self.stay = nn.Parameter(torch.full((2, 2), -6.0))
        self.pool = nn.Sequential(nn.Linear(7 * pooled, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(dim, dim))
        self.summary = nn.Sequential(nn.Linear(3 * kinds + 3, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList(TestViewBlock(dim, dropout) for _ in range(depth))
        self.out = nn.LayerNorm(dim)
        self.quality = nn.Linear(dim, 4)       # PSNR without and with the candidate, then the same for SSIM
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, BINS))
        edges = torch.linspace(*symlog(torch.tensor([MIN_GAIN, max_gain])).tolist(), BINS + 1)
        self.register_buffer("edges", edges)
        self.register_buffer("centers", symexp((edges[1:] + edges[:-1]) / 2))
        self.register_buffer("mid", torch.zeros(4))      # Mean of the targets of quality, set by fit_targets()
        self.theta = nn.Parameter(torch.zeros(CALIBRATION))  # See tier_log_probs()
        self.width = nn.Parameter(torch.zeros(()))       # Log of the width of the bell curve, in symlog units
        self.scores = self.field_gain = None             # Of the last forward()

    decode = ViewGainPerceiver.decode

    @torch.no_grad()
    def fit_quantiles(self, batches):
        numbers, overall, evidence, amounts = [], [], [], []
        for batch in batches:
            for values, name in ((numbers, "numbers"), (overall, "overall"), (evidence, "evidence"), (amounts, "amounts")):
                values.append(batch[name])
        numbers, overall, evidence, amounts = map(torch.cat, (numbers, overall, evidence, amounts))
        step = -(-len(numbers) // CHUNK)
        self.view.fit(numbers[::step].flatten(0, -2))
        self.whole.fit(overall[::step].flatten(0, -2))
        self.belief.fit(evidence, amounts)

    @torch.no_grad()
    def fit_targets(self, targets: tuple[Tensor, Tensor]):
        """targets: errors() of the training data."""
        self.mid.copy_(torch.stack([values[..., k].mean() for k in range(2) for values in targets]))

    def choose_points(self, device) -> Tensor:
        if not self.training or self.kept >= 1:
            return torch.arange(ALL, device=device)
        return torch.cat((torch.randperm(POINTS, device=device)[:int(POINTS * self.kept)],
                          POINTS + torch.randperm(LOOSE, device=device)[:int(LOOSE * self.kept)]))

    def forward(self, batch: dict) -> Tensor:
        """Bin logits [set * candidate,14,BINS]."""
        points = Points(batch, self.choose_points(batch["points"].device))
        M, x = points.M, self.view(batch["numbers"]) + self.whole(batch["overall"])[:, :, None]
        before, after, fixed, means = self.belief(points)
        price, always = self.price.exp().T, self.floor.exp() + fixed @ self.stay.exp().T
        score_before = -10 * (before @ price + always).log10()           # [set,14,2], PSNR and SSIM
        score_after = -10 * (after @ price + always[:, None]).log10()    # [set,candidate,14,2]
        before_, gain = score_before[:, None].expand(-1, M, -1, -1), score_after[..., 0] - score_before[:, None, :, 0]
        center, log_before, log_after = symlog(gain), (before + 1e-5).log()[:, None].expand_as(after), (after + 1e-5).log()
        x = x + self.summary(torch.cat((
            log_before / 3 + 1, log_after / 3 + 1, (log_before - log_after).clamp(-6, 6), center[..., None],
            before_[..., :1] / 10 - 2.5, score_after[..., :1] / 10 - 2.5), dim=-1)) + self.pool(means)
        x = self.norm(x)
        for block in self.blocks:
            x = block(x)
        state = self.out(x)
        self.scores = score_before, score_after, self.quality(state) + self.mid
        self.field_gain = gain.detach()
        logits = self.head(x) - (symlog(self.centers) - center[..., None]).square() / (2 * (2 * self.width).exp())
        return logits.flatten(0, 1)

    def loss(self, logits: Tensor, truth: Tensor, candidates: int, rank_weight: float = 1.0) -> Tensor:
        """As in ViewGainPerceiver, but the ranking compares ratios of gains instead of differences in dB,
        which say almost nothing for view sets with many context views, where all gains are small."""
        decoded = self.decode(logits)
        gain, true_gain = decoded["gains"].mean(dim=1), truth.mean(dim=1)
        tiers = F.nll_loss(tier_log_probs(**decoded, theta=self.theta), gain_tiers(true_gain))

        def ratio(values):
            return (values.clamp(min=0) + RATIO_FLOOR).log().view(-1, candidates)

        return (hl_gauss_loss(logits, symlog(truth), self.edges)
                + MEAN_WEIGHT * F.smooth_l1_loss(gain, true_gain, beta=0.25) + tiers
                + rank_weight * listnet_loss(ratio(gain), ratio(true_gain), RATIO_TEMPERATURE))

    def error_loss(self, targets: tuple[Tensor, Tensor]) -> Tensor:
        """Loss of the last forward() on the PSNR and SSIM of the test views, see BeliefData.errors(). They are predicted
        twice, by the beliefs and after the blocks."""
        (before, after), (own_before, own_after, quality) = targets, self.scores
        scores = sum(F.smooth_l1_loss(own, true) for k in (0, 1) for own, true in (
            (own_before[..., k], before[..., k]), (own_after[..., k], after[..., k]),
            (quality[..., 2 * k].mean(dim=1), before[..., k]), (quality[..., 2 * k + 1], after[..., k])))
        return SCORE_WEIGHT * scores
