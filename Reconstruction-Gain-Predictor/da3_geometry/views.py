"""Per-view patch tokens of two more frozen backbones, projected into candidates by tokens.py.

  dinov3  DINOv3 ViT-L/16 (LVD-1689M), each context view encoded on its own at 512 px:
          32x32 patches, final-norm outputs of layers 12 and 24
  lvsm    the production LVSM scene encoder: its last-layer outputs at the context image
          patches, 64x64 per view at 512 px, from the same RGB loading as lvsm_features.py

Both return unit-normalized tokens [layers, views, side, side, channels] and foreground
patch masks [views, side, side]. Neither sees the candidate image or decodes the candidate.
"""
from pathlib import Path
import sys

import torch

from src.data.batches import collate_gain_samples, device_batch
from src.models.lvsm import LVSM_PATCH_SIZE, LVSMFeatureBackbone
from src.utils.file_io import file_sha256
from .backbone import imagenet_normalized, load_colors

DINO_REPO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINO_REV = "ea8dc2863c51be0a264bab82070e3e8836b02d51"
DINO_BYTES = 1212559808
DINO_LAYERS = (12, 24)
DINO_RESOLUTION = 512
LVSM_RESOLUTION = 512
EXTRAS = ("dinov3", "lvsm")


def foreground(masks, side):
    """Patches whose pixels are more than half object; all patches if no view has any."""
    views, size = masks.shape[:2]
    patch = size // side
    cells = torch.from_numpy(masks.reshape(views, side, patch, side, patch).mean((2, 4)) > .5)
    return cells if cells.any() else torch.ones_like(cells)


def dino_checksum(runtime):
    """SHA-256 recorded by prepare.sh at the first download, verified against the weights."""
    weights = Path(runtime) / "dinov3/model.safetensors"
    record = weights.with_name(weights.name + ".sha256")
    if not record.is_file() or not weights.is_file() or weights.stat().st_size != DINO_BYTES:
        raise ValueError("Missing DINOv3 weights. Run prepare.sh RUNTIME dinov3 on the login node.")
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


class LVSMImageTokens:
    channels = 768

    def __init__(self, checkpoint, device, backbone=None):
        self.backbone = backbone or LVSMFeatureBackbone(Path(checkpoint), LVSM_RESOLUTION)
        self.backbone.to(device)
        self.device = device

    @torch.inference_mode()
    def __call__(self, sample, resolution=LVSM_RESOLUTION):
        batch = device_batch(collate_gain_samples([sample], resolution), self.device)
        images = batch["images"].float() / 255.
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            tokens = self.backbone.encoder.encode_image_tokens(images, batch["context_poses"], batch["mask"],
                                                               batch["context_intrinsics"])
        side = resolution // LVSM_PATCH_SIZE
        views = len(sample.image_paths)
        tokens = tokens.float().cpu().reshape(1, views, side, side, -1)
        _, masks = load_colors(sample.image_paths, resolution)
        return torch.nn.functional.normalize(tokens, dim=-1), foreground(masks, side)


def checkpoint_spec(name, runtime=None, lvsm_checkpoint=None):
    if name == "dinov3":
        return dict(repository=DINO_REPO, revision=DINO_REV, checkpoint_sha256=dino_checksum(runtime), layers=list(DINO_LAYERS),
                    resolution=DINO_RESOLUTION)
    return dict(checkpoint_sha256=file_sha256(lvsm_checkpoint), layer="encoder-last-image-tokens",
                resolution=LVSM_RESOLUTION)


def load_extra(name, args):
    if name == "dinov3":
        return DinoV3(args.runtime, args.device)
    return LVSMImageTokens(args.lvsm_checkpoint, args.device)

