"""Seed 77 of the earlier VIN-NBV runs as score files, until the cluster run with the new labels exists.

vin_nbv_old (PSNR gain, 200 epochs) already left the candidates below 0 dB out of training and checkpoint selection, so its
ranking is a fair reference. It has the paper's 15 equally frequent classes and never saw a redundant view.
vin_nbv_rri (RRI) has labels of its own, which the PSNR rules do not touch.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from baselines.data import OLD_OUTPUT, OUTPUT, SPLITS, save_scores

for old, new in (("vin_nbv", "vin_nbv_old"), ("vin_nbv_rri", "vin_nbv_rri")):
    saved = torch.load(OLD_OUTPUT / old / "scores.pt", weights_only=True)
    save_scores(OUTPUT / new / "scores.pt", {k: (saved[k]["keys"], saved[k]["scores"][:1]) for k in SPLITS})
    print(f"{OUTPUT / new / 'scores.pt'}: seed 77")
