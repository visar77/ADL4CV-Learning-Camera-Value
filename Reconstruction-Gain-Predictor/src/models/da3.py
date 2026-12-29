"""Depth Anything 3 (DA3-LARGE-1.1): depth maps of all context images of a view set at once, with their known cameras.

It runs from the folder $DA3_ROOT, by default da3_geometry/runtime, which da3_geometry/prepare.sh of the da3 branch
builds: the DA3 code in source/, its Python packages in deps/, and the weights in model/model.safetensors.
"""
from pathlib import Path
import os
import sys

from torch import Tensor, nn
import torch

from src.utils.file_io import PROJECT_ROOT

SIDE = 504                       # Side of the images in pixels: 36 x 36 patches of 14
LINE = (1.135, -0.021)           # See correct_depth().
LINE_TWO_VIEWS = (1.012, 0.030)


def correct_depth(depth: Tensor, distance: float) -> Tensor:
    """Depth maps [view,S,S] of one view set (0 = none) without the typical error of DA3.

    DA3 puts the surface too far away and makes it too flat. The line was fitted on 40 training view sets, against the shape
    carved from all 100 training images of the object. distance: of the cameras from the center of the object.
    """
    slope, offset = LINE_TWO_VIEWS if len(depth) == 2 else LINE
    return torch.where(depth > 0, distance + slope * (depth - distance) + offset, 0.0)


class DA3Depth(nn.Module):
    """DA3 with frozen weights."""

    def __init__(self, device):
        super().__init__()
        root = Path(os.environ.get("DA3_ROOT", PROJECT_ROOT / "da3_geometry" / "runtime"))
        source, weights = root / "source" / "src", root / "model" / "model.safetensors"
        if not source.is_dir() or not weights.is_file():
            raise FileNotFoundError(f"No Depth Anything 3 in {root}. Build it with da3_geometry/prepare.sh of the da3 "
                                    "branch, or set DA3_ROOT.")
        for path in (source, root / "deps"):
            if str(path) not in sys.path:
                sys.path.append(str(path))
        from depth_anything_3.cfg import create_object, load_config
        from safetensors.torch import load_file

        self.network = create_object(load_config(str(source / "depth_anything_3" / "configs" / "da3-large.yaml")))
        state = {key.removeprefix("model."): value for key, value in load_file(str(weights)).items()}
        # The file stores parameters that several layers share only once.
        parameters = dict(self.network.named_parameters(remove_duplicate=False))
        stored = {id(parameter): state[key] for key, parameter in parameters.items() if key in state}
        state |= {key: stored[id(parameter)] for key, parameter in parameters.items()
                  if key not in state and id(parameter) in stored}
        self.network.load_state_dict(state)
        self.requires_grad_(False).eval().to(device)

    @torch.inference_mode()
    def forward(self, rgba: Tensor, cameras: Tensor, focal: float) -> tuple[Tensor, Tensor]:
        """Depth in world units and confidence [view,SIDE,SIDE] of one view set, before correct_depth().

        rgba: [view,4,SIDE,SIDE] color times alpha, and alpha. cameras: [view,4,4] OpenCV camera-to-world.
        DA3 gets the cameras relative to the first one, scaled to a median distance of 1, and predicts them again. The true
        distances between the cameras, divided by the predicted ones, give the depth its unit.
        """
        views, device = len(rgba), rgba.device
        poses = torch.linalg.inv(cameras) @ cameras[:1]
        poses[:, :3, 3] /= torch.linalg.inv(poses)[:, :3, 3].norm(dim=1).median().clamp(min=0.1)
        intrinsics = torch.tensor([[focal * SIDE, 0, SIDE / 2], [0, focal * SIDE, SIDE / 2], [0, 0, 1]], device=device)
        mean, std = (torch.tensor(x, device=device).view(3, 1, 1) for x in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        with torch.autocast(device.type, torch.bfloat16):
            out = self.network(((rgba[:, :3] - mean) / std)[None], poses[None], intrinsics.expand(1, views, 3, 3))
        predicted = out["extrinsics"][0].float()
        centers = -(predicted[:, :3, :3].transpose(1, 2) @ predicted[:, :3, 3:])[..., 0]
        a, b = torch.triu_indices(views, views, 1)
        unit = ((cameras[a, :3, 3] - cameras[b, :3, 3]).norm(dim=1) / (centers[a] - centers[b]).norm(dim=1)).median()
        return out["depth"][0].float() * unit, out["depth_conf"][0].float()
