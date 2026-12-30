"""Can the world azimuth be read from relative poses? Yes, if the context cameras fit the lattice at one turn only.

Relative poses hide a turn of all cameras about the vertical axis. For every validation action the context and candidate
cameras are turned by 0-359 degrees, and each turn is scored by the mean angle to the nearest of the 100 lattice cameras.
If only turns near 0 fit, a model that knows the lattice from training can recover where the fixed test cameras are.
With --jitter the cameras are first moved as in training.
"""
from pathlib import Path

import train_views as tv

import numpy as np
import torch

from src.data import pose_jitter

tv.prepare(Path(__file__).parent / "output/inputs.pt")
torch.set_num_threads(4)
state, lattice = tv.D["jitter"], tv.D["jitter"]["directions"].float()
rows = torch.tensor(tv.D["ranked"]["validation"])[::10]
angles = torch.arange(360).deg2rad()
turn = torch.zeros(360, 3, 3)
turn[:, 0, 0] = turn[:, 1, 1] = angles.cos()
turn[:, 1, 0], turn[:, 0, 1], turn[:, 2, 2] = angles.sin(), -angles.sin(), 1
for radius in (0., .5):
    rotation = pose_jitter.sampler(state, radius).rotations(77, 1)[0] if radius else None
    context, candidate, mask = pose_jitter.jittered_cameras(state, rows, rotation)
    found = []
    for c, q, m in zip(context, candidate, mask):
        d = torch.nn.functional.normalize(torch.cat((c[m], q[None]))[:, :3, 3], dim=1).float()
        fit = ((d @ turn.transpose(1, 2)) @ lattice.T).amax(2).clamp(-1, 1).acos().mean(1)
        best = int(fit.argmin())
        found.append((int(m.sum()), min(best, 360 - best)))
    views, error = np.array(found).T
    print(f"jitter {radius}: azimuth recovered within 10 degrees in {(error <= 10).mean():.1%} of {len(error)} cases;",
          ", ".join(f"{a}-{b} views {(error[(views >= a) & (views <= b)] <= 10).mean():.0%}" for a, b in ((2, 3), (4, 6), (7, 14))))
