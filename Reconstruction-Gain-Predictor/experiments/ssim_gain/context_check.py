"""How far does knowing only the context get? Every candidate is given the true mean gain of its ten candidates."""
import numpy as np
import torch

import tiers  # noqa: F401  (import paths)
import train_ssim as ts

import train_views as tv
from src.models.classifier import GainTiers

psnr = ts.prepare()
for name, gains in (("PSNR", psnr), ("SSIM", tv.D["gains"])):
    cuts = GainTiers.fit(gains[tv.D["ranked"]["train"]]).cutoffs.numpy()
    for split in ("validation", "test"):
        rows = torch.tensor(tv.D["ranked"][split])
        g = gains[rows].numpy()[tv.slates(rows)]
        ranks = g.ravel().argsort().argsort().reshape(g.shape)
        between = ranks.mean(1).var() / ranks.var()
        same = np.broadcast_to(g.mean(1, keepdims=True), g.shape)
        print(f"{name} {split:11s} context mean only: top-1 (dynamic tiers) "
              f"{100 * (tiers.level(same, cuts) == tiers.level(g, cuts)).mean():.1f} %, rank variance between contexts {100 * between:.0f} %")
