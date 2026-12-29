"""VGGT-1B: depth maps of all context images of a view set at once.

VGGT (facebook/VGGT-1B) doesn't get the camera poses. It predicts cameras and depth, and the distances between the true
cameras, divided by those between the predicted ones, give the depth its unit.

It runs from a checkout of github.com/facebookresearch/vggt in $VGGT_ROOT, by default beside this repository, with the
weights model.pt from huggingface.co/facebook/VGGT-1B in $VGGT_WEIGHTS, by default in the torch hub cache.
"""
from pathlib import Path
import os
import sys

from torch import Tensor, nn
from torch.nn import functional as F
import torch

from src.utils.file_io import PROJECT_ROOT

SIDE = 518           # Side of the images in pixels: 37 x 37 patches of 14. VGGT was trained with it, and 392 is much worse.
FRAMES_AT_ONCE = 4   # Views that go through the depth head together.


class VGGTDepth(nn.Module):
    """The parts of VGGT that cameras and depth need, with frozen weights."""

    def __init__(self, device):
        super().__init__()
        root = Path(os.environ.get("VGGT_ROOT", PROJECT_ROOT.parents[1] / "vggt"))
        weights = Path(os.environ.get("VGGT_WEIGHTS", Path(torch.hub.get_dir()) / "checkpoints" / "model.pt"))
        if not (root / "vggt").is_dir():
            raise FileNotFoundError(f"No VGGT checkout in {root}. Clone github.com/facebookresearch/vggt or set VGGT_ROOT.")
        if not weights.is_file():
            raise FileNotFoundError(f"No VGGT weights at {weights}. Download model.pt of facebook/VGGT-1B from Hugging "
                                    "Face or set VGGT_WEIGHTS.")
        if str(root) not in sys.path:
            sys.path.append(str(root))
        # vggt.models.vggt would also need huggingface_hub.
        from vggt.heads.camera_head import CameraHead
        from vggt.heads.dpt_head import DPTHead
        from vggt.models.aggregator import Aggregator

        self.aggregator = Aggregator(img_size=SIDE, patch_size=14, embed_dim=1024)
        self.camera_head = CameraHead(dim_in=2048)
        self.depth_head = DPTHead(dim_in=2048, output_dim=2, activation="exp", conf_activation="expp1")
        state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        parts = ("aggregator", "camera_head", "depth_head")
        self.load_state_dict({key: value for key, value in state.items() if key.split(".")[0] in parts})
        self.aggregator.to(torch.bfloat16)  # Saves 2 GB. The heads stay in full precision.
        self.requires_grad_(False).eval().to(device)

    @torch.inference_mode()
    def forward(self, rgba: Tensor, cameras: Tensor, focal: float) -> tuple[Tensor, Tensor]:
        """Depth in world units and confidence [view,SIDE,SIDE] of one view set.

        rgba: [view,4,SIDE,SIDE] color times alpha, and alpha. cameras: [view,4,4] OpenCV camera-to-world.
        The object fills only a part of the images. All cameras look at its center, so VGGT gets the smallest centered
        window that holds the object in all views. The depth is put back into the full image afterwards.
        """
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        views, alpha = len(rgba), rgba[:, 3]
        where = (alpha.amax(dim=0) > 0).nonzero().float() + 0.5
        zoom = ((where / SIDE * 2 - 1).abs().max() * 1.05).clamp(0.2, 1.0).item() if len(where) else 1.0
        images = _window(rgba[:, :3], zoom)[None]
        with torch.autocast(rgba.device.type, torch.bfloat16):
            tokens, start = self.aggregator(images)
        tokens = [None if layer is None else layer.float() for layer in tokens]
        predicted, _ = pose_encoding_to_extri_intri(self.camera_head(tokens)[-1], (SIDE, SIDE))
        depth, confidence = self.depth_head(tokens, images=images, patch_start_idx=start,
                                            frames_chunk_size=FRAMES_AT_ONCE)
        depth, confidence = (_window(x[0].float().view(views, 1, SIDE, SIDE), 1 / zoom, "nearest")[:, 0]
                             for x in (depth, confidence))

        small, solid, distance = depth[:, ::2, ::2], alpha[:, ::2, ::2] > 0.99, cameras[:, :3, 3].norm(dim=1).mean()
        unit = torch.tensor(torch.nan)
        if views > 2:
            predicted = predicted[0].float()
            centers = -(predicted[:, :3, :3].transpose(1, 2) @ predicted[:, :3, 3:])[..., 0]
            a, b = torch.triu_indices(views, views, 1)
            unit = ((cameras[a, :3, 3] - cameras[b, :3, 3]).norm(dim=1) / (centers[a] - centers[b]).norm(dim=1)).median()
        # Two views have only one distance between cameras, which is too uncertain. With more, the predicted cameras rarely
        # fail, but then the surface lies where no object can be: the objects fit into a ball of radius 1.
        if not -1 < small[solid].median() * unit - distance < 0.5 and solid.any():
            unit = fit_unit(small, alpha[:, ::2, ::2], cameras, focal)
        return depth * unit, confidence


def _window(x: Tensor, zoom: float, mode: str = "bilinear") -> Tensor:
    """The centered window of x [N,C,H,W] that is `zoom` times as wide, at SIDE x SIDE pixels, zero outside of x."""
    ticks = ((torch.arange(SIDE, device=x.device) + 0.5) / SIDE * 2 - 1) * zoom
    grid = torch.stack(torch.meshgrid(ticks, ticks, indexing="xy"), dim=-1)[None].expand(len(x), -1, -1, -1)
    return F.grid_sample(x, grid, mode=mode, padding_mode="zeros", align_corners=False)


def fit_unit(depth: Tensor, alpha: Tensor, cameras: Tensor, focal: float, points: int = 400, near: float = 0.04,
             conflict: float = 0.5, low: float = -0.5, high: float = 0.25, steps: int = 76) -> Tensor:
    """The unit at which the depth maps [view,S,S] of one view set agree best with each other under the true cameras.

    Points of every view are moved into the other views. They score where they meet the depth surface there, and lose where
    they lie in front of it or outside the object. The search starts from the unit that puts the median depth at the
    distance of the cameras from the center of the object. The surface is closer, so it goes further down than up.
    """
    views, size, device = len(depth), depth.shape[-1], depth.device
    solid = alpha > 0.99
    outline = F.max_pool2d((alpha > 0).float()[:, None], 5, 1, 2)[:, 0] > 0
    units = (cameras[:, :3, 3].norm(dim=1).mean() / depth[solid].median()
             * torch.linspace(low, high, steps, device=device).exp())
    order = torch.rand(views, size * size, device=device, generator=torch.Generator(device).manual_seed(0))
    pick = order.masked_fill(~solid.flatten(1), 2).argsort(dim=1)[:, :points]
    use, z = solid.flatten(1).gather(1, pick), depth.flatten(1).gather(1, pick)
    y, x = (pick // size + 0.5) / size - 0.5, (pick % size + 0.5) / size - 0.5
    turned = torch.einsum("nij,npj->npi", cameras[:, :3, :3], torch.stack((x / focal * z, y / focal * z, z), dim=-1))
    world = cameras[:, None, :3, 3] + units[:, None, None, None] * turned  # [step, view, point, 3]
    score = torch.zeros(steps, device=device)
    for j in range(views):
        local = (world - cameras[j, :3, 3]) @ cameras[j, :3, :3]
        column, row = (((local[..., k] / local[..., 2].clamp(min=1e-3) * focal + 0.5) * size).long() for k in (0, 1))
        inside = (local[..., 2] > 0.1) & (column >= 0) & (column < size) & (row >= 0) & (row < size)
        column, row = column.clamp(0, size - 1), row.clamp(0, size - 1)
        gap = local[..., 2] - units[:, None, None] * depth[j][row, column]
        meet = torch.where(inside & solid[j][row, column],
                           (-(gap / near) ** 2).exp() - conflict * (gap < -2 * near), 0.0)
        others = use & (torch.arange(views, device=device) != j)[:, None]
        score += ((meet - conflict * ~(inside & outline[j][row, column])) * others).sum(dim=(1, 2))
    return units[score.argmax()]
