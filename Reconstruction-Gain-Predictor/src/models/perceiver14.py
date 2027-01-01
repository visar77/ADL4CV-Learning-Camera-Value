"""Perceiver14: one query per test view, and one distribution over the PSNR gain on each of the 14 test views.

The mean of the 14 expected gains ranks the candidates. The gain tier has no output of its own: tier_log_probs() derives it
from this mean and the spread of the 14 distributions. The tiers are always the six fixed ones (FIXED_CUTOFFS), whatever
GAIN_TIERS says. Tier 0, no gain, is mostly redundant candidates, which repeat a context camera.
"""
import math

from torch import Tensor, nn
from torch.nn import functional as F
import torch

from src.models.classifier import FIXED_CUTOFFS
from src.models.losses import listnet_loss
from src.utils.geometry import world_to_candidate_frame

TESTS = 14
BINS = 32
MIN_GAIN = -0.6      # Lower end of the bins in dB. The upper end is the setting max_gain.
SCALE = 0.25         # dB. symlog() is about linear below it and logarithmic above.
BANDS = 4            # Frequencies of the Fourier encoding of rays and positions
CENTER_BANDS = 3     # ... of the centers of the test cameras
ANGLE_NUMBERS = 15   # view_angles()
HULL_NUMBERS = 9     # hull_numbers()
LOOKS = 10           # Color, edge and mask numbers of a patch, see src/data/perceiver14.py
CALIBRATION = 10     # Parameters of tier_log_probs(). The last three belong to tier 0.
MEAN_WEIGHT = 0.5    # Weight of the loss on the mean gain
TEMPERATURE = 0.5    # Of the ranking loss, in dB


def symlog(gain: Tensor) -> Tensor:
    return gain.sign() * (gain.abs() / SCALE).log1p()


def symexp(value: Tensor) -> Tensor:
    return value.sign() * SCALE * value.abs().expm1()


def fourier_encode(x: Tensor, bands: int) -> Tensor:
    frequencies = 2.0 ** torch.arange(bands, device=x.device, dtype=x.dtype) * math.pi
    waves = x[..., None] * frequencies
    return torch.cat((x, waves.sin().flatten(-2), waves.cos().flatten(-2)), dim=-1)


def hl_gauss_loss(logits: Tensor, values: Tensor, edges: Tensor) -> Tensor:
    """Cross-entropy of bins with these edges against a Gaussian around each value that is 0.75 bins wide."""
    sigma = 0.75 * (edges[1] - edges[0])
    cdf = torch.special.ndtr((edges - values.clamp(edges[0], edges[-1])[..., None]) / sigma)
    target = cdf.diff(dim=-1).clamp(min=1e-7)
    return -(target / target.sum(dim=-1, keepdim=True) * logits.log_softmax(dim=-1)).sum(dim=-1).mean()


def gain_tiers(gains: Tensor) -> Tensor:
    return torch.bucketize(gains.contiguous(), gains.new_tensor(FIXED_CUTOFFS), right=True).masked_fill(gains <= 0, 0)


def tier_log_probs(gains: Tensor, std: Tensor, entropy: Tensor, theta: Tensor) -> Tensor:
    """Log-probabilities [...,6] of the tiers from the outputs of Perceiver14.decode(), each [...,14].

    Tier 0 has a probability of its own, because redundant candidates gain exactly 0 dB, which no Gaussian describes. It is a
    logistic function of the mean gain and the spread of the bins. The other tiers share the rest by a Gaussian in symlog
    space around the mean gain. Its width starts from the spread of the bins, so uncertain views give less certain tiers. With
    theta = 0 the width is that spread itself. theta corrects the width, the center and the logistic function.
    """
    gain = gains.mean(dim=-1)
    x = symlog(gain)
    spread = std.square().mean(dim=-1).sqrt() / (SCALE + gain.abs())  # In symlog units, by the slope of symlog
    width = (theta[0] + theta[1] * x + theta[2] * x * x + (1 + theta[5]) * spread.clamp(min=1e-3).log()
             + theta[6] * entropy.mean(dim=-1) / math.log(BINS)).clamp(-3, 3).exp()
    limits = symlog(gain.new_tensor(FIXED_CUTOFFS[1:])) - (x + theta[3] + theta[4] * x)[..., None]
    below = torch.special.ndtr(limits / width[..., None])
    ends = torch.zeros_like(below[..., :1])
    others = torch.cat((ends, below, ends + 1), dim=-1).diff(dim=-1).clamp(min=1e-6).log()
    none = 2 + theta[7] - (10 + theta[8]) * x + theta[9] * spread.clamp(min=1e-3).log()  # Even odds at about 0.05 dB
    none = none.clamp(-14, 14)[..., None]
    return torch.cat((F.logsigmoid(none), F.logsigmoid(-none) + others), dim=-1)


def fit_calibration(truth: Tensor, decoded: dict[str, Tensor]) -> Tensor:
    """The theta of tier_log_probs() with the lowest log loss for true mean gains [...] and decoded outputs [...,14]."""
    theta = torch.zeros(CALIBRATION, requires_grad=True)
    optimizer = torch.optim.LBFGS([theta], max_iter=100, line_search_fn="strong_wolfe")
    decoded = {name: values.float().cpu().flatten(0, -2) for name, values in decoded.items()}
    tiers = gain_tiers(truth.cpu().flatten())

    def closure():
        optimizer.zero_grad()
        loss = F.nll_loss(tier_log_probs(**decoded, theta=theta), tiers)
        loss.backward()
        return loss

    optimizer.step(closure)
    return theta.detach()


# ---------------------------------------------------------------- Layers


def encoder(width: int, dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, dim), nn.GELU(), nn.Linear(dim, dim), nn.LayerNorm(dim))


def feed_forward(dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 4, dim),
                         nn.Dropout(dropout))


def split_heads(x: Tensor, heads: int, parts: int = 1) -> tuple[Tensor, ...]:
    """[batch,length,parts * dim] to `parts` tensors [batch,head,length,dim / heads]."""
    return x.unflatten(-1, (parts, heads, -1)).movedim(-2, 1).unbind(dim=-2)


def padding_bias(padding: Tensor, dtype: torch.dtype) -> Tensor:
    bias = torch.zeros(padding.shape, device=padding.device, dtype=dtype).masked_fill(padding, float("-inf"))
    return bias[:, None, None]


class SelfAttentionBlock(nn.Module):
    """Transformer block between all patch tokens of a view set."""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1 = nn.LayerNorm(dim)
        self.qkv_proj = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = feed_forward(dim, dropout)

    def forward(self, x: Tensor, padding: Tensor) -> Tensor:
        query, key, value = split_heads(self.qkv_proj(self.norm1(x)), self.heads, 3)
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=padding_bias(padding, query.dtype),
                                             dropout_p=self.dropout if self.training else 0.0)
        x = x + F.dropout(self.out_proj(out.transpose(1, 2).flatten(2)), self.dropout, self.training)
        return (x + self.ffn(self.norm2(x))).masked_fill(padding[..., None], 0.0)


class BiasedPerceiverBlock(nn.Module):
    """The queries read the patch tokens, steered by a bias per head, then exchange what they found."""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.q_norm1 = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, dim * 2)
        self.out_proj = nn.Linear(dim, dim)
        self.q_norm2 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = feed_forward(dim, dropout)

    def forward(self, queries: Tensor, tokens: Tensor, padding: Tensor, bias: Tensor) -> Tensor:
        query, = split_heads(self.q_proj(self.q_norm1(queries)), self.heads)
        key, value = split_heads(self.kv_proj(self.kv_norm(tokens)), self.heads, 2)
        out = F.scaled_dot_product_attention(query, key, value,
                                             attn_mask=bias.to(query.dtype) + padding_bias(padding, query.dtype),
                                             dropout_p=self.dropout if self.training else 0.0)
        queries = queries + F.dropout(self.out_proj(out.transpose(1, 2).flatten(2)), self.dropout, self.training)
        normalized = self.q_norm2(queries)
        queries = queries + self.self_attn(normalized, normalized, normalized, need_weights=False)[0]
        return queries + self.ffn(self.ffn_norm(queries))


# ---------------------------------------------------------------- Geometry


def view_angles(batch: dict) -> Tensor:
    """[candidate,14,ANGLE_NUMBERS]: how the context cameras and the candidate lie around every test view.

    Number of views and its inverse, cosine to the candidate and to the three nearest context views, how much nearer the
    candidate is than the best two, density of the context views at two scales, the farthest one, the two context views
    nearest to the candidate, and how the candidate and the nearest context view lie to each other.
    """
    valid, tests = batch["valid"], batch["tests"]
    candidates, views = valid.shape
    source = F.normalize(batch["src"][:, :, :3, 3], dim=-1)
    candidate = F.normalize(batch["cand"][:, :3, 3], dim=-1)
    count = valid.float().sum(dim=1, keepdim=True).clamp(min=1)

    def for_all_tests(values):
        return values[:, None].expand(-1, TESTS, -1)

    cosine = torch.einsum("bni,ti->btn", source, tests).masked_fill(~valid[:, None], -1.0)
    best, nearest = cosine.topk(min(3, views), dim=-1)
    best = F.pad(best, (0, 3 - best.shape[-1]), value=-1.0)

    def density(width):
        return (((cosine - 1) / width).exp() * valid[:, None]).sum(dim=-1, keepdim=True)

    own = (candidate @ tests.T)[..., None]
    near_candidate = torch.einsum("bi,bni->bn", candidate, source).masked_fill(~valid, -1.0)
    near_candidate = near_candidate.topk(min(2, views), dim=-1).values
    near_candidate = F.pad(near_candidate, (0, 2 - near_candidate.shape[-1]), value=-1.0)
    neighbor = source.gather(1, nearest[..., :1].expand(candidates, TESTS, 3))
    to_candidate = F.normalize(candidate[:, None] - tests[None], dim=-1)
    to_neighbor = F.normalize(neighbor - tests[None], dim=-1)
    return torch.cat((
        for_all_tests(torch.cat((count / 10, 1 / count), dim=-1)), own, best,
        F.relu(own - best[..., :1]), F.relu(own - best[..., 1:2]), density(0.10), density(0.35),
        cosine.masked_fill(~valid[:, None], 1.0).amin(dim=-1, keepdim=True), for_all_tests(near_candidate),
        (candidate[:, None] * neighbor).sum(dim=-1, keepdim=True),
        (to_candidate * to_neighbor).sum(dim=-1, keepdim=True)), dim=-1)


def hull_numbers(batch: dict) -> Tensor:
    """[candidate,14,HULL_NUMBERS]: how much of the visual hull every test view sees, how badly the context views cover
    that, and what the candidate adds."""
    points, normals = batch["hull_points"], batch["hull_normals"]  # [set, point, 3], padded with zeros
    sets, M = len(points), len(batch["cand"]) // len(points)
    real = batch["hull_valid"].float()
    count = real.sum(dim=-1, keepdim=True).clamp(min=1)

    def straight(centers, sees):
        """[set,camera,point]: how straight the cameras see the points, 0 if they don't."""
        toward = F.normalize(centers[:, :, None] - points[:, None], dim=-1)
        return F.relu((toward * normals[:, None]).sum(dim=-1)) * sees

    context = straight(batch["src"][::M, :, :3, 3], batch["hull_context"] & batch["valid"][::M, :, None])
    tests = straight((batch["tests"] * batch["radius"]).expand(sets, -1, -1), batch["hull_tests"]) * real[:, None]
    candidates = straight(batch["cand"][:, :3, 3].unflatten(0, (sets, M)), batch["hull_candidates"]) * real[:, None]
    best = context.topk(min(2, context.shape[1]), dim=1).values
    first, second = best[:, 0], best[:, 1] if best.shape[1] > 1 else torch.zeros_like(best[:, 0])
    weights = tests / tests.sum(dim=-1, keepdim=True).clamp(min=1e-4)
    new, stereo = F.relu(candidates - first[:, None]), F.relu(candidates - second[:, None])

    def of_test(values):
        return values[:, None].expand(sets, M, TESTS)

    def of_candidate(values):
        return values[:, :, None].expand(sets, M, TESTS)

    def seen_by_test(values):
        return torch.einsum("bts,bms->bmt", weights, values)

    return torch.stack((
        of_test(tests.sum(dim=-1) / count), of_candidate(candidates.sum(dim=-1) / count),
        of_test(torch.einsum("bts,bs->bt", weights, 1 - first)), of_test(torch.einsum("bts,bs->bt", weights, 1 - second)),
        seen_by_test(new), seen_by_test(stereo), seen_by_test(candidates), of_candidate(new.sum(dim=-1) / count),
        batch["hull_volume"][:, None, None].expand(sets, M, TESTS)), dim=-1).flatten(0, 1)


def world_rays(batch: dict) -> tuple[Tensor, Tensor]:
    """Directions and moments [set,token,3] of the patch rays in the world."""
    sets = len(batch["tokens"])
    cameras = batch["src"][::len(batch["src"]) // sets]
    cameras = cameras[torch.arange(sets, device=cameras.device)[:, None], batch["view"]]
    directions = (cameras[..., :3, :3] @ batch["rays"][..., None])[..., 0]
    return directions, torch.cross(cameras[..., :3, 3] / batch["radius"], directions, dim=-1)


def candidate_rays(batch: dict) -> tuple[Tensor, Tensor]:
    """Directions and moments [candidate,token,3] of the patch rays in the frame of every candidate."""
    M = len(batch["cand"]) // len(batch["tokens"])
    rotation, center = world_to_candidate_frame(batch["src"], batch["cand"])
    view, rays = (batch[name].repeat_interleave(M, 0) for name in ("view", "rays"))
    at = torch.arange(len(view), device=view.device)[:, None]
    directions = (rotation[at, view] @ rays[..., None])[..., 0]
    return directions, torch.cross(center[at, view] / batch["radius"], directions, dim=-1)


# ---------------------------------------------------------------- Models


class ViewGainPerceiver(nn.Module):
    """What Perceiver14 and Perceiver14V2 share: the layers, the output, and the loss.

    A batch holds whole view sets. Tensors that describe a view set have one row per set, those that describe a candidate
    have one row per candidate, with the candidates of a set next to each other. src and valid are repeated for every
    candidate. The keys are described in src/data/perceiver14.py.
    """

    def __init__(self, *, token: int, world: int, ray: int, query: int, pair: int, dim: int, depth: int, heads: int,
                 latents: int, context_layers: int, dropout: float, token_dropout: float, max_gain: float):
        """token, world, ray, query, pair: widths of the inputs of the encoders."""
        super().__init__()
        self.token_dropout = token_dropout
        self.feat_proj = nn.Sequential(nn.Linear(token, dim), nn.LayerNorm(dim))
        self.world_ray_proj = encoder(world, dim)
        self.ctx_blocks = nn.ModuleList(SelfAttentionBlock(dim, heads, dropout) for _ in range(context_layers))
        self.ray_proj = encoder(ray, dim)
        self.latents = nn.Parameter(torch.randn(1, latents, dim) * 0.02)
        self.bias_mlp = nn.Sequential(nn.Linear(pair, heads * 2), nn.GELU(), nn.Linear(heads * 2, heads))
        self.blocks = nn.ModuleList(BiasedPerceiverBlock(dim, heads, dropout) for _ in range(depth))
        self.place = encoder(query, dim)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim // 2), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(dim // 2, BINS))
        edges = torch.linspace(*symlog(torch.tensor([MIN_GAIN, max_gain])).tolist(), BINS + 1)
        self.register_buffer("edges", edges)
        self.register_buffer("centers", symexp((edges[1:] + edges[:-1]) / 2))
        self.theta = nn.Parameter(torch.zeros(CALIBRATION))  # See tier_log_probs()
        self.register_load_state_dict_pre_hook(self._extend_theta)

    @staticmethod
    def _extend_theta(_, state, prefix, *args):
        """Runs before 31 December 2026 had no tier 0, and three parameters less. Its odds then stay at their start."""
        theta = state.get(prefix + "theta")
        if theta is not None and len(theta) < CALIBRATION:
            state[prefix + "theta"] = F.pad(theta, (0, CALIBRATION - len(theta)))

    def share_context(self, tokens: Tensor, places: Tensor, padding: Tensor) -> Tensor:
        """The patch tokens after the attention between all context views, once per view set."""
        tokens = (tokens + self.world_ray_proj(places)).masked_fill(padding[..., None], 0.0)
        for block in self.ctx_blocks:
            tokens = block(tokens, padding)
        return tokens

    def read(self, tokens: Tensor, places: Tensor, padding: Tensor, queries: Tensor, pairs: Tensor) -> Tensor:
        """States of the queries [candidate,14,dim]. tokens and padding: [set,token,...]. places: [candidate,token,...], the
        tokens as seen from the candidate. queries: [candidate,14,dim]. pairs: [candidate,14,token,...], inputs of the bias."""
        M = len(queries) // len(tokens)
        dropped = None
        if self.training and self.token_dropout:
            dropped = torch.rand(padding.shape, device=padding.device) < self.token_dropout
            dropped = dropped & ~(padding | dropped).all(dim=1, keepdim=True)
        padding = (padding if dropped is None else padding | dropped).repeat_interleave(M, 0)
        tokens = (tokens.repeat_interleave(M, 0) + self.ray_proj(places)).masked_fill(padding[..., None], 0.0)
        latents = self.latents.expand(len(queries), -1, -1)
        # No bias for the latents. PyTorch has a faster attention kernel for contiguous masks, which also needs less memory.
        bias = F.pad(self.bias_mlp(pairs).permute(0, 3, 1, 2), (0, 0, 0, latents.shape[1])).contiguous()
        queries = torch.cat((queries, latents), dim=1)
        for block in self.blocks:
            queries = block(queries, tokens, padding, bias)
        return queries[:, :TESTS]

    def output(self, states: Tensor, batch: dict) -> Tensor:
        """Bin logits [candidate,14,BINS] from the states of the queries."""
        return self.head(states).float()

    def decode(self, logits: Tensor) -> dict[str, Tensor]:
        """Expected gain in dB, its standard deviation in dB and the entropy of the bins, each [...,14]."""
        probabilities = logits.softmax(dim=-1)
        gains = probabilities @ self.centers
        variance = ((self.centers - gains[..., None]).square() * probabilities).sum(dim=-1)
        entropy = -(probabilities * logits.log_softmax(dim=-1)).sum(dim=-1)
        return {"gains": gains, "std": variance.clamp(min=1e-6).sqrt(), "entropy": entropy}

    def loss(self, logits: Tensor, truth: Tensor, candidates: int, rank_weight: float = 1.0) -> Tensor:
        """truth: gains [candidate,14] in dB. HL-Gauss on every test view, and on the mean gain SmoothL1, the log loss of
        its tier and, times rank_weight, ListNet inside every view set of `candidates` consecutive rows."""
        decoded = self.decode(logits)
        gain, true_gain = decoded["gains"].mean(dim=1), truth.mean(dim=1)
        tiers = F.nll_loss(tier_log_probs(**decoded, theta=self.theta), gain_tiers(true_gain))
        return (hl_gauss_loss(logits, symlog(truth), self.edges)
                + MEAN_WEIGHT * F.smooth_l1_loss(gain, true_gain, beta=0.25) + tiers
                + rank_weight * listnet_loss(gain.view(-1, candidates), true_gain.view(-1, candidates), TEMPERATURE))


class Perceiver14(ViewGainPerceiver):
    """Tokens are DINOv2 patches with color, edge and mask numbers. The geometry comes from the camera rays, and from the
    visual hull of the context masks.

    Weight names match the runs under runs/perceiver-14view, so their weights load into a model with the same sizes.
    """

    def __init__(self, feature_dim: int, dim: int = 256, depth: int = 3, heads: int = 8, latents: int = 16,
                 context_layers: int = 2, dropout: float = 0.15, token_dropout: float = 0.15, max_gain: float = 8.0):
        rays = 6 * (1 + 2 * BANDS)
        super().__init__(token=feature_dim + LOOKS, world=rays + 2, ray=rays + 3,
                         query=3 * (1 + 2 * CENTER_BANDS) + ANGLE_NUMBERS + HULL_NUMBERS, pair=3,
                         dim=dim, depth=depth, heads=heads, latents=latents, context_layers=context_layers,
                         dropout=dropout, token_dropout=token_dropout, max_gain=max_gain)

    def forward(self, batch: dict) -> Tensor:
        """Bin logits [candidate,14,BINS]."""
        sets, T = batch["tokens"].shape[:2]
        M = len(batch["cand"]) // sets
        tests, candidate = batch["tests"], batch["cand"]
        few = (1 / batch["valid"][::M].float().sum(dim=1).clamp(min=1))[:, None, None].expand(sets, T, 1)

        tokens = self.feat_proj(torch.cat((batch["tokens"], batch["looks"]), dim=-1))
        directions, moments = world_rays(batch)
        places = fourier_encode(torch.cat((directions, moments), dim=-1), BANDS)
        tokens = self.share_context(tokens, torch.cat((places, batch["area"], few), dim=-1), batch["pad"])

        view = batch["view"].repeat_interleave(M, 0)
        source = F.normalize(batch["src"][:, :, :3, 3], dim=-1)
        to_candidate = torch.einsum("bi,bni->bn", F.normalize(candidate[:, :3, 3], dim=-1), source).gather(1, view)
        places = torch.cat((fourier_encode(torch.cat(candidate_rays(batch), dim=-1), BANDS), to_candidate[..., None],
                            batch["area"].repeat_interleave(M, 0), few.repeat_interleave(M, 0)), dim=-1)

        centers = (tests * batch["radius"] - candidate[:, None, :3, 3]) @ candidate[:, :3, :3] / batch["radius"]
        queries = self.place(torch.cat((fourier_encode(centers, CENTER_BANDS), view_angles(batch), hull_numbers(batch)),
                                       dim=-1))
        to_test = torch.einsum("bni,ti->btn", source, tests).gather(2, view[:, None].expand(-1, TESTS, -1))
        along_test = -torch.einsum("bti,qi->bqt", directions, tests).repeat_interleave(M, 0)
        pairs = torch.stack((to_test, to_candidate[:, None].expand_as(to_test), along_test), dim=-1)
        return self.output(self.read(tokens, places, batch["pad"], queries, pairs), batch)
