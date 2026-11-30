"""Load RGB tensors and pad variable-length camera sets for neural networks."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import math

from PIL import Image
from torch import Tensor
from torch.nn.functional import interpolate
import numpy as np
import torch

from src.utils.geometry import geometry_features, to_opencv

DEFAULT_IMAGE_SIZE = 512


def collate_cameras(samples):
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    views = max(len(s.context_poses) for s in samples)
    poses = torch.eye(4).flatten().repeat(len(samples), views, 1)
    mask = torch.zeros(len(samples), views, dtype=torch.bool)
    intrinsics = torch.tensor([1., 1., .5, .5]).repeat(len(samples), views, 1)
    query_intrinsics = torch.tensor([1., 1., .5, .5]).repeat(len(samples), 1)
    queries = []
    calibrated = True
    for i, sample in enumerate(samples):
        count = len(sample.context_poses)
        poses[i, :count] = to_opencv(torch.tensor(sample.context_poses).reshape(-1, 4, 4),
                                     sample.camera_convention).flatten(1)
        queries.append(to_opencv(torch.tensor(sample.candidate_pose).reshape(4, 4),
                                 sample.camera_convention).flatten())
        mask[i, :count] = True
        if sample.context_intrinsics and sample.candidate_intrinsics:
            intrinsics[i, :count] = torch.tensor(sample.context_intrinsics)
            query_intrinsics[i] = torch.tensor(sample.candidate_intrinsics)
        else:
            calibrated = False
    return {"context_poses": poses, "candidate_pose": torch.stack(queries), "mask": mask,
            "context_intrinsics": intrinsics if calibrated else None,
            "candidate_intrinsics": query_intrinsics if calibrated else None}


@lru_cache(maxsize=64)
def _resized_image(path, image_size, modified_ns, file_size):
    """Bounded per-worker cache; changed files get a fresh cache key."""
    with Image.open(path) as image:
        image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1)


def collate_gain_samples(samples, image_size=DEFAULT_IMAGE_SIZE):
    if image_size < 1:
        raise ValueError("image_size must be positive")
    batch = collate_cameras(samples)
    images = torch.zeros(len(samples), batch["mask"].shape[1], 3, image_size, image_size, dtype=torch.uint8)
    for i, sample in enumerate(samples):
        for j, path in enumerate(sample.image_paths):
            stat = Path(path).stat()
            images[i, j] = _resized_image(str(path), image_size, stat.st_mtime_ns, stat.st_size)
    batch["images"] = images
    return batch


def prepare_images(images: Tensor, image_size: int) -> Tensor:
    """Convert RGB tensors from uint8/0..255 into normalized model input."""
    if images.dtype == torch.uint8:
        images = images.float() / 255.0
    elif images.is_floating_point():
        images = images.float()  # Floating input contract: [0, 1].
    else:
        raise TypeError("Images must be uint8 [0,255] or floating point [0,1].")
    batch, views, channels, height, width = images.shape
    if (height, width) != (image_size, image_size):
        images = interpolate(
            images.reshape(batch * views, channels, height, width),
            size=(image_size, image_size), mode="bilinear", align_corners=False,
        ).reshape(batch, views, channels, image_size, image_size)
    return images


def device_batch(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def pose_features(samples):
    batch = collate_cameras(samples)
    return geometry_features(batch["context_poses"], batch["candidate_pose"], batch["mask"])


def _context_images(images, image_size):
    if isinstance(images, (str, Path, Image.Image)) or getattr(images, "ndim", None) == 3:
        images = [images]
    tensors, sizes = [], []
    for image in images:
        if isinstance(image, (str, Path)):
            with Image.open(image) as source:
                image = source.convert("RGB")
        elif not isinstance(image, Image.Image):
            if isinstance(image, torch.Tensor):
                image = image.detach().cpu().permute(1, 2, 0).numpy()
            image = np.asarray(image)
            if image.ndim != 3 or image.shape[-1] not in {3, 4}:
                raise ValueError("Images must be RGB/RGBA arrays [H,W,C] or tensors [C,H,W].")
            if np.issubdtype(image.dtype, np.floating):
                if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                    raise ValueError("Floating RGB input must be finite and in [0,1].")
                image = np.round(image * 255).astype(np.uint8)
            elif image.dtype != np.uint8:
                raise ValueError("Images must use uint8 [0,255] or floating point [0,1].")
            image = Image.fromarray(image)
        sizes.append(image.size)
        image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        tensors.append(torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1))
    if not tensors:
        raise ValueError("At least one context image is required.")
    return torch.stack(tensors)[None], sizes


def _poses(values, expected=None):
    values = torch.as_tensor(values, dtype=torch.float32)
    if values.numel() == 0 or values.numel() % 16:
        raise ValueError("Camera poses must be 4x4 camera-to-world matrices.")
    values = values.reshape(-1, 4, 4)
    if not torch.isfinite(values).all() or (expected is not None and len(values) != expected):
        raise ValueError("Camera poses must be finite and match the image count.")
    if not torch.allclose(values[:, 3], torch.tensor([0., 0., 0., 1.]).expand(len(values), -1), atol=1e-5):
        raise ValueError("Camera-to-world poses must have bottom row [0,0,0,1].")
    return values


def _intrinsics(values, sizes, fov=None):
    count = len(sizes)
    dimensions = torch.tensor(sizes, dtype=torch.float32)
    if values is None:
        if fov is None or not math.isfinite(fov) or not 0 < fov < math.pi:
            raise ValueError("Provide intrinsics or camera_angle_x in radians (between 0 and pi).")
        fx = 1 / (2 * math.tan(fov / 2))
        result = torch.tensor([fx, fx, .5, .5]).repeat(count, 1)
        result[:, 1] *= dimensions[:, 0] / dimensions[:, 1]
    else:
        values = torch.as_tensor(values, dtype=torch.float32)
        if values.shape == (3, 3):
            values = values[None].expand(count, -1, -1)
        elif values.shape == (4,):
            values = values[None].expand(count, -1)
        if values.shape == (count, 3, 3):
            if not torch.allclose(values[:, 0, 1], torch.zeros(count), atol=1e-6):
                raise ValueError("Skewed intrinsic matrices are not supported.")
            result = torch.stack((values[:, 0, 0] / dimensions[:, 0], values[:, 1, 1] / dimensions[:, 1],
                                  values[:, 0, 2] / dimensions[:, 0], values[:, 1, 2] / dimensions[:, 1]), -1)
        elif values.shape == (count, 4):
            result = values.clone()
        else:
            raise ValueError("Intrinsics must be pixel K [3,3]/[N,3,3] or normalized [4]/[N,4].")
    if not torch.isfinite(result).all() or (result[:, :2] <= 0).any():
        raise ValueError("Intrinsics must be finite with positive focal lengths.")
    return result
