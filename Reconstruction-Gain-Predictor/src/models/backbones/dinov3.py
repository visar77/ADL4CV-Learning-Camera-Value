"""Frozen DINOv3 ViT-L/16 (LVD-1689M), each context view encoded on its own at 512 px.

32x32 patches, final-norm outputs of layers 12 and 24. Returns unit-normalized tokens
[layers, views, side, side, channels] and foreground patch masks [views, side, side].
"""
from pathlib import Path
import sys

import torch

from src.utils.file_io import file_sha256
from .images import foreground, imagenet_normalized, load_colors

DINO_REPO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINO_REV = "ea8dc2863c51be0a264bab82070e3e8836b02d51"
DINO_BYTES = 1212559808
DINO_LAYERS = (12, 24)
DINO_RESOLUTION = 512


def dino_checksum(runtime):
    """SHA-256 recorded by prepare.sh at the first download, verified against the weights."""
    weights = Path(runtime) / "dinov3/model.safetensors"
    record = weights.with_name(weights.name + ".sha256")
    if not record.is_file() or not weights.is_file() or weights.stat().st_size != DINO_BYTES:
        raise ValueError("Missing DINOv3 weights. Run cluster/prepare.sh RUNTIME dinov3 on the login node.")
    checksum = record.read_text().strip()
    if file_sha256(weights) != checksum:
        raise ValueError("DINOv3 weights differ from the checksum recorded by prepare.sh.")
    return checksum


class DinoV3:
    channels = 1024

    def __init__(self, runtime, device, model=None):
        if model is None:
            directory = Path(runtime) / "dinov3"
            dino_checksum(runtime)
            sys.path[:0] = [str(Path(runtime) / "hf_deps")]
            from transformers import DINOv3ViTModel
            model = DINOv3ViTModel.from_pretrained(directory, torch_dtype=torch.float32)
        self.model = model.requires_grad_(False).eval().to(device)
        self.device = device
        self.patch = model.config.patch_size
        self.prefix = 1 + model.config.num_register_tokens
        self.channels = model.config.hidden_size

    @torch.inference_mode()
    def __call__(self, sample, layers=DINO_LAYERS, resolution=DINO_RESOLUTION):
        colors, masks = load_colors(sample.image_paths, resolution)
        side = resolution // self.patch
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            out = self.model(pixel_values=imagenet_normalized(colors).to(self.device), output_hidden_states=True)
        # hidden_states[0] is the embedding output; hidden_states[l] follows block l.
        tokens = torch.stack([self.model.norm(out.hidden_states[layer])[:, self.prefix:] for layer in layers])
        tokens = tokens.float().cpu().reshape(len(layers), len(colors), side, side, -1)
        return torch.nn.functional.normalize(tokens, dim=-1), foreground(masks, side)
