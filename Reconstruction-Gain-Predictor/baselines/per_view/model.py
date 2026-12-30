"""Network of the per_view baseline: context-first head that is asked for the gain on given test cameras, and its camera inputs."""
import torch
from torch import Tensor, nn

from src.data import pose_jitter
from src.data.pose_jitter import pose9
from src.models.heads import ContextFirstHead
from src.utils.geometry import RELATIVE_POSE_DIM, apply_frame, context_frame, relative_camera_poses


def relative_to_candidate(cameras, candidate, context, mask):
    """[B, T, 9] cameras in the candidate frame, laid out and scaled as relative_camera_poses does for the context."""
    centers, valid = context[..., :3, 3], mask[..., None]
    count = valid.sum(1, keepdim=True)
    centroid = centers.masked_fill(~valid, 0).sum(1, keepdim=True) / count
    spread = ((centers - centroid).square().masked_fill(~valid, 0).sum((1, 2)) / count[:, 0, 0]).sqrt()
    scale = torch.where(spread > 1e-6, spread, torch.ones_like(spread))[:, None, None]
    inverse = candidate[:, None, :3, :3].transpose(-1, -2)
    offset = (inverse @ (cameras[..., :3, 3] - candidate[:, None, :3, 3])[..., None])[..., 0]
    return torch.cat((torch.asinh(offset / scale),
                      (inverse @ cameras[..., :3, :2]).transpose(-1, -2).flatten(-2)), -1)


def camera_inputs(state, rows, tests, rotation=None):
    """Pose inputs of a batch. The jitter turns context and candidate cameras; the test cameras stay exact.

    Returns relative [B, V, 9], in_context [B, V, 9], candidate [B, 9] as pose_jitter.pose_inputs, then
    test_relative [B, T, V, 9]: each context view in the frame of each test camera
    test_pose     [B, T, 18]:   each test camera in the candidate frame and in the context frame"""
    context, candidate, mask = pose_jitter.jittered_cameras(state, rows, rotation)
    usual = pose_jitter.pose_inputs(state, rows, rotation)
    b, v, t = *mask.shape, len(tests)
    tests = tests.expand(b, t, 4, 4)
    test_relative = relative_camera_poses(context.repeat_interleave(t, 0), tests.reshape(-1, 4, 4),
                                          mask.repeat_interleave(t, 0))[..., :RELATIVE_POSE_DIM]
    test_pose = torch.cat((relative_to_candidate(tests, candidate, context, mask),
                           pose9(apply_frame(tests, *context_frame(context, mask)))), -1)
    return *usual, test_relative.reshape(b, t, v, RELATIVE_POSE_DIM), test_pose


class TestViewHead(ContextFirstHead):
    """ContextFirstHead with one output row per test camera, [B, T, output_dim].

    Each test camera is a query of its own: it sees the context views in its own frame, itself relative to the
    candidate and in the context frame, and the summary the head already forms for the candidate. All test
    cameras share the weights and carry no index, so their order cannot matter."""
    __test__ = False  # not a pytest class

    def __init__(self, view_dim: int, extra_dim: int = 0, *, width: int = 64, heads: int = 4, **options):
        super().__init__(view_dim, extra_dim + 4 * width, width=width, heads=heads, **options)
        self.test_relation = nn.Sequential(nn.Linear(RELATIVE_POSE_DIM, width), nn.GELU(), nn.Linear(width, width))
        self.test_query = nn.Sequential(nn.Linear(2 * RELATIVE_POSE_DIM, width), nn.GELU(), nn.Linear(width, width))
        self.test_norm = nn.LayerNorm(width)
        self.test_readout = nn.MultiheadAttention(width, heads, batch_first=True)

    def read(self, attention, query: Tensor, keys: Tensor, mask: Tensor) -> Tensor:
        valid = mask[..., None]
        return torch.cat((attention(query[:, None], keys, keys, key_padding_mask=~mask, need_weights=False)[0][:, 0],
                          keys.masked_fill(~valid, 0).sum(1) / valid.sum(1),
                          keys.masked_fill(~valid, -torch.inf).amax(1)), -1)

    def forward(self, views, mask, relative, candidate, extra, test_relative, test_pose) -> Tensor:
        b, t, v, _ = test_relative.shape
        tokens = self.encode_context(views, mask)
        summary = self.read(self.readout, self.query(candidate),
                            self.readout_norm(tokens + self.relation(relative)), mask)
        query = self.test_query(test_pose)
        keys = self.test_norm(tokens[:, None] + self.test_relation(test_relative))
        seen = self.read(self.test_readout, query.flatten(0, 1), keys.flatten(0, 1), mask.repeat_interleave(t, 0))
        shared = torch.cat((summary, extra), -1)[:, None].expand(b, t, -1)
        return self.head(torch.cat((shared, seen.reshape(b, t, -1), query), -1))
