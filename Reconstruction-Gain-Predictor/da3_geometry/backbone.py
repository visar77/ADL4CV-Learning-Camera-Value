"""Frozen DA3-Large forward on calibrated square FastGS renders."""
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from .geometry import cameras, surface_clouds

SOURCE_REV = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
WEIGHTS_SHA = "eaf2ae06df55889ad23eb245c82e2dd2a30c0cbf7e3d873a118fa5ed27a3e421"


def depth_scale(pred_w2c, true_c2w):
    """Recover the length unit from distinct context baselines, including two-view orbits."""
    rotations, translations = pred_w2c[:, :3, :3], pred_w2c[:, :3, 3:4]
    predicted = -(rotations.transpose(0, 2, 1) @ translations)[..., 0]
    known = true_c2w[:, :3, 3]
    a, b = np.triu_indices(len(known), 1)
    source = np.linalg.norm(predicted[a] - predicted[b], axis=1)
    target = np.linalg.norm(known[a] - known[b], axis=1)
    valid = (source > 1e-6) & (target > 1e-6) & np.isfinite(source)
    if not valid.any():
        raise ValueError("DA3 depth scale requires two cameras with a nonzero predicted and known baseline.")
    return np.median(target[valid] / source[valid])


class Extractor:
    def __init__(self, runtime, device):
        source = runtime / "source"
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != SOURCE_REV:
            raise ValueError("DA3 source revision differs from the pinned release. Run prepare.sh.")
        sys.path[:0] = [str(runtime / "deps"), str(source / "src")]
        from depth_anything_3.cfg import create_object, load_config
        from safetensors.torch import load_file

        cfg = load_config(str(source.resolve() / "src/depth_anything_3/configs/da3-large.yaml"))
        self.device = device
        self.model = create_object(cfg)
        state = load_file(str(runtime / "model/model.safetensors"))
        state = {k.removeprefix("model."): v for k, v in state.items()}
        # Safetensors stores the shared auxiliary LayerNorm once. Expand only actual
        # parameter aliases, and let strict loading catch any other missing keys.
        by_parameter = {id(p): state[k] for k, p in self.model.named_parameters(remove_duplicate=False)
                        if k in state}
        for k, p in self.model.named_parameters(remove_duplicate=False):
            if k not in state and id(p) in by_parameter:
                state[k] = by_parameter[id(p)]
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False).eval().to(device)

    @torch.inference_mode()
    def context(self, sample, resolution, stride):
        colors, masks = [], []
        for path in sample.image_paths:
            with Image.open(path) as im:
                if im.width != im.height or "A" not in im.getbands():
                    raise ValueError(f"Expected a square render with foreground alpha: {path}")
                rgba = np.asarray(im.convert("RGBA").resize((resolution, resolution), Image.Resampling.BILINEAR))
            alpha = rgba[..., 3]
            colors.append(rgba[..., :3].astype(np.float32) * (alpha[..., None] / 65025.))
            masks.append(alpha >= 128)
        rgb = torch.from_numpy(np.stack(colors).astype(np.float32)).permute(0, 3, 1, 2)
        rgb = (rgb - rgb.new_tensor([.485, .456, .406])[:, None, None]) / rgb.new_tensor([.229, .224, .225])[:, None, None]
        poses = cameras(sample.context_poses, sample.camera_convention)
        extrinsics = torch.from_numpy(np.linalg.inv(poses) @ poses[:1])
        # DA3 conditions on translations in the first camera frame, normalized by the median distance.
        radii = torch.linalg.inv(extrinsics)[:, :3, 3].norm(dim=-1)
        extrinsics[:, :3, 3] /= radii.median().clamp_min(.1)
        k = torch.eye(3).repeat(len(poses), 1, 1)
        k[:, 0, 0], k[:, 1, 1], k[:, 0, 2], k[:, 1, 2] = torch.tensor(sample.context_intrinsics).T * resolution
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            out = self.model(rgb[None].to(self.device), extrinsics[None].to(self.device), k[None].to(self.device))
        depth, confidence, predicted = [out[key][0].float().cpu().numpy() for key in ("depth", "depth_conf", "extrinsics")]
        if not np.isfinite(depth).all() or not np.isfinite(confidence).all():
            raise ValueError(f"Nonfinite DA3 output for {sample.scene_id} / {sample.experiment_id}")
        depth *= depth_scale(predicted, poses)
        return surface_clouds(depth, confidence, np.stack(masks), poses, sample.context_intrinsics, stride)
