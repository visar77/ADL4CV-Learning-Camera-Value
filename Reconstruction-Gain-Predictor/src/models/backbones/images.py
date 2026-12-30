"""Loading context renders for the frozen backbones, and their foreground patches."""
import numpy as np
from PIL import Image
import torch


def load_colors(paths, resolution):
    """Alpha-premultiplied RGB [V, R, R, 3] in [0, 1] (black background) and alpha >= 128 masks [V, R, R]."""
    colors, masks = [], []
    for path in paths:
        with Image.open(path) as im:
            if im.width != im.height or "A" not in im.getbands():
                raise ValueError(f"Expected a square render with foreground alpha: {path}")
            rgba = np.asarray(im.convert("RGBA").resize((resolution, resolution), Image.Resampling.BILINEAR))
        alpha = rgba[..., 3]
        colors.append(rgba[..., :3].astype(np.float32) * (alpha[..., None] / 65025.))
        masks.append(alpha >= 128)
    return np.stack(colors).astype(np.float32), np.stack(masks)


def imagenet_normalized(colors):
    """[V, R, R, 3] colors in [0, 1] -> [V, 3, R, R] with the ImageNet mean/std used by DA3 and DINOv3."""
    rgb = torch.from_numpy(colors).permute(0, 3, 1, 2)
    return (rgb - rgb.new_tensor([.485, .456, .406])[:, None, None]) / rgb.new_tensor([.229, .224, .225])[:, None, None]


def foreground(masks, side):
    """Patches whose pixels are more than half object; all patches if no view has any."""
    views, size = masks.shape[:2]
    patch = size // side
    cells = torch.from_numpy(masks.reshape(views, side, patch, side, patch).mean((2, 4)) > .5)
    return cells if cells.any() else torch.ones_like(cells)
