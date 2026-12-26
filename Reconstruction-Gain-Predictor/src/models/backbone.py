"""Image backbones (ConvNeXt, ResNet, DINOv2, DINOv3) that turn context views into patch-grid features."""
import importlib
import os
import shutil
import sys
from pathlib import Path
from typing import Optional
from urllib.error import HTTPError

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

DINOV3_COMMIT = "6876159a11b4df116f30f667f8c9888617df0751"  # Of github.com/facebookresearch/dinov3


class FeatureExtractor(nn.Module):
    """
    Shared 2D image backbone returning patch-grid features (B, N, H_p, W_p, C).

    Supported backbones:
    - "convnext_tiny"      (stride 32 -> 768 ch,  stride 16 -> 384 ch)
    - "convnext_small"     (stride 32 -> 768 ch,  stride 16 -> 384 ch)
    - "resnet50"           (stride 32 -> 2048 ch, stride 16 -> 1024 ch)
    - "dinov2_vits14"      (patch 14  -> 384 ch,  pool_factor=1 or 2)
    - "dinov2_vitb14"      (patch 14  -> 768 ch,  pool_factor=1 or 2)
    - "dinov2_vitl14"      (patch 14  -> 1024 ch, pool_factor=1 or 2)
    - "dinov2_vits14_reg"  (patch 14  -> 384 ch,  with register tokens)
    - "dinov2_vitb14_reg"  (patch 14  -> 768 ch,  with register tokens)
    - "dinov2_vitl14_reg"  (patch 14  -> 1024 ch, with register tokens)
    - "dinov3_vits16"      (patch 16  -> 384 ch,  pool_factor=1 or 2)
    - "dinov3_vits16plus"  (patch 16  -> 384 ch,  pool_factor=1 or 2)
    - "dinov3_vitb16"      (patch 16  -> 768 ch,  pool_factor=1 or 2)
    - "dinov3_vitl16"      (patch 16  -> 1024 ch, pool_factor=1 or 2)

    Pass `multi_layers=(5, 8, 11)` on ViT backbones to concatenate mid + late
    layers (preserving texture and local geometry alongside high-level semantics).
    """

    def __init__(
        self,
        name: str = "convnext_tiny",
        stride: int = 32,
        pretrained: bool = True,
        freeze: bool = True,
        normalize_input: bool = True,
        chunk_size: Optional[int] = None,
        pool_factor: int = 1,
        multi_layers: Optional[tuple[int, ...]] = None,
    ):
        super().__init__()
        self.name = name
        self.is_dinov2 = name.startswith("dinov2_")
        self.is_dinov3 = name.startswith("dinov3_")
        self.is_vit = self.is_dinov2 or self.is_dinov3
        self.normalize_input = normalize_input
        self.chunk_size = chunk_size
        self.pool_factor = pool_factor
        self.multi_layers = tuple(multi_layers) if multi_layers is not None else None

        if self.multi_layers is not None and not self.is_vit:
            raise ValueError("multi_layers is only supported for DINOv2 / DINOv3 ViT backbones.")

        if self.is_dinov2:
            self.stride = 14
            self.encoder, base_dim = self._build_dinov2(name, pretrained)
        elif self.is_dinov3:
            self.stride = 16
            self.encoder, base_dim = self._build_dinov3(name, pretrained)
        else:
            if stride not in (16, 32):
                raise ValueError(f"Unsupported stride {stride}; choose 16 or 32.")
            self.stride = stride
            self.encoder, base_dim = self._build_cnn(name, stride, pretrained)

        self.out_dim = base_dim * len(self.multi_layers) if self.multi_layers is not None else base_dim

        if pool_factor > 1:
            self.spatial_pool = nn.AvgPool2d(kernel_size=pool_factor, stride=pool_factor)
        else:
            self.spatial_pool = nn.Identity()

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

        self.frozen = False
        self.set_trainable(not freeze)

    @staticmethod
    def _build_cnn(name: str, stride: int, pretrained: bool) -> tuple[nn.Module, int]:
        weights = "DEFAULT" if pretrained else None

        if name in ("convnext_tiny", "convnext_small"):
            fn = getattr(tv_models, name)
            m = fn(weights=weights)
            children = list(m.features.children())
            if stride == 32:
                return nn.Sequential(*children[:8]), 768
            return nn.Sequential(*children[:6]), 384

        if name == "resnet50":
            m = tv_models.resnet50(weights=weights)
            layers = [m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3]
            if stride == 32:
                layers.append(m.layer4)
                return nn.Sequential(*layers), 2048
            return nn.Sequential(*layers), 1024

        raise ValueError(f"Unknown backbone: {name}")

    @staticmethod
    def _build_dinov2(name: str, pretrained: bool) -> tuple[nn.Module, int]:
        if not pretrained:
            raise ValueError(
                "torch.hub DINOv2 always loads pretrained weights. "
                "Set pretrained=True when using dinov2_* backbones."
            )
        encoder = torch.hub.load("facebookresearch/dinov2", name)
        return encoder, encoder.embed_dim

    @staticmethod
    def _build_dinov3(name: str, pretrained: bool) -> tuple[nn.Module, int]:
        if name not in ("dinov3_vits16", "dinov3_vits16plus", "dinov3_vitb16", "dinov3_vitl16"):
            raise ValueError(f"Unknown backbone: {name}")
        folder = Path(torch.hub.get_dir()) / f"dinov3-{DINOV3_COMMIT}"
        if not folder.exists():
            archive = folder.with_name(folder.name + ".zip")
            archive.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(
                f"https://github.com/facebookresearch/dinov3/archive/{DINOV3_COMMIT}.zip", str(archive)
            )
            shutil.unpack_archive(archive, folder.parent)
            archive.unlink()
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
        build = getattr(importlib.import_module("dinov3.hub.backbones"), name)

        weights = os.environ.get("DINOV3_WEIGHTS")
        options = {"weights": weights} if pretrained and weights else {}
        try:
            encoder = build(pretrained=pretrained, **options)
        except HTTPError as error:
            raise RuntimeError(
                f"Could not download the {name} weights ({error}). Request them from Meta and set DINOV3_WEIGHTS; "
                "see FeatureExtractor._build_dinov3()."
            ) from error
        return encoder, encoder.embed_dim

    def grid_size(self, img_size: tuple[int, int]) -> tuple[int, int]:
        H, W = img_size
        return (
            (H // self.stride) // self.pool_factor,
            (W // self.stride) // self.pool_factor,
        )

    def set_trainable(self, trainable: bool) -> None:
        self.frozen = not trainable
        for p in self.encoder.parameters():
            p.requires_grad = trainable
        if self.frozen:
            self.encoder.eval()

    def train(self, mode: bool = True) -> "FeatureExtractor":
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def _forward_single_chunk(self, x: torch.Tensor) -> torch.Tensor:
        if not self.is_vit:
            return self.encoder(x)

        H, W = x.shape[-2:]
        H_dino = (H // self.stride) * self.stride
        W_dino = (W // self.stride) * self.stride
        if H != H_dino or W != W_dino:
            x = F.interpolate(x, size=(H_dino, W_dino), mode="bilinear", align_corners=False)

        if self.multi_layers is not None:
            if not hasattr(self.encoder, "get_intermediate_layers"):
                raise RuntimeError(f"{self.name} does not expose get_intermediate_layers().")
            layers = self.encoder.get_intermediate_layers(
                x, n=self.multi_layers, reshape=True, norm=True
            )
            return torch.cat(layers, dim=1)

        out = self.encoder.forward_features(x)
        patch_tokens = out["x_norm_patchtokens"]  # (B_chunk, H_p*W_p, C)
        B_chunk, _, C = patch_tokens.shape
        H_p, W_p = H_dino // self.stride, W_dino // self.stride
        return patch_tokens.transpose(1, 2).reshape(B_chunk, C, H_p, W_p)

    def _run_encoder(self, x: torch.Tensor) -> torch.Tensor:
        if self.chunk_size is None or x.shape[0] <= self.chunk_size:
            return self._forward_single_chunk(x)
        chunks = [
            self._forward_single_chunk(x[i : i + self.chunk_size])
            for i in range(0, x.shape[0], self.chunk_size)
        ]
        return torch.cat(chunks, dim=0)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, N, 3, H, W) float tensor in [0, 1] if normalize_input=True

        Returns:
            feats:  (B, N, H_p, W_p, out_dim)
        """
        B, N, C, H, W = images.shape
        x = images.reshape(B * N, C, H, W)

        if self.normalize_input:
            x = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)

        if self.frozen:
            with torch.no_grad():
                f = self._run_encoder(x)
        else:
            f = self._run_encoder(x)

        f = self.spatial_pool(f)
        _, C_out, H_p, W_p = f.shape
        return f.permute(0, 2, 3, 1).reshape(B, N, H_p, W_p, C_out)
