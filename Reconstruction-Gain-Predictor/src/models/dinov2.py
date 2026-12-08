"""Frozen DINOv2 image embeddings and their reproducible model identity."""
from pathlib import Path

import torch
from torch import nn

from src.data.batches import prepare_images
from src.utils.file_io import file_sha256

DINO_MODEL_ID = "facebook/dinov2-base"
DINO_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
DINO_IMAGE_SIZE = 224
DINO_FEATURE_DIM = 768
DINO_PATCH_SIZE = 14
DINO_PATCH_GRID = DINO_IMAGE_SIZE // DINO_PATCH_SIZE
DINO_PREPROCESSING = "rgb-square-bilinear-imagenet-patch-mean-v1"
DINO_PATCH_PREPROCESSING = "rgb-square-bilinear-imagenet-patch-tokens-fp16-v1"
DINO_CONFIG_SHA256 = "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70"
DINO_WEIGHTS_SHA256 = "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"


def dinov2_spec(feature_type="global"):
    spec = {
        "name": "dinov2",
        "model_id": DINO_MODEL_ID,
        "revision": DINO_REVISION,
        "config_sha256": DINO_CONFIG_SHA256,
        "weights_sha256": DINO_WEIGHTS_SHA256,
        "embedding_dim": DINO_FEATURE_DIM,
        "image_size": DINO_IMAGE_SIZE,
        "preprocessing": DINO_PREPROCESSING,
    }
    if feature_type == "patches":
        spec.update(preprocessing=DINO_PATCH_PREPROCESSING, patch_grid=[DINO_PATCH_GRID, DINO_PATCH_GRID])
    elif feature_type != "global":
        raise ValueError(f"Unknown DINOv2 feature type {feature_type!r}.")
    return spec


def resolve_dinov2_snapshot(path=None):
    if path is None:
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            repo_id=DINO_MODEL_ID, revision=DINO_REVISION,
            allow_patterns=["config.json", "model.safetensors"],
        )
    path = Path(path)
    for filename, expected in (("config.json", DINO_CONFIG_SHA256),
                               ("model.safetensors", DINO_WEIGHTS_SHA256)):
        file = path / filename
        if not file.is_file():
            raise FileNotFoundError(f"DINOv2 snapshot is missing {file}.")
        if file_sha256(file) != expected:
            raise ValueError(f"DINOv2 snapshot file {file} does not match the pinned pretrained model.")
    return path


class DINOv2FeatureBackbone(nn.Module):
    feature_dim = DINO_FEATURE_DIM

    def __init__(self, snapshot):
        super().__init__()
        from transformers import Dinov2Model

        self.encoder = Dinov2Model.from_pretrained(
            str(snapshot), local_files_only=True, use_safetensors=True,
        )
        if self.encoder.config.hidden_size != DINO_FEATURE_DIM or self.encoder.config.patch_size != DINO_PATCH_SIZE:
            raise ValueError("Expected the pinned DINOv2-base architecture.")
        self.register_buffer("rgb_mean", torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("rgb_std", torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1),
                             persistent=False)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def encode_patches(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("DINOv2 images must have shape [batch, 3, height, width].")
        images = prepare_images(images[:, None], DINO_IMAGE_SIZE)[:, 0]
        pixels = (images - self.rgb_mean) / self.rgb_std
        tokens = self.encoder(pixel_values=pixels).last_hidden_state
        return tokens[:, 1:]

    @torch.no_grad()
    def encode_images(self, images):
        return self.encode_patches(images).mean(dim=1)
