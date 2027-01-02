"""Baseline scores from before the rules of 2027-01-02 (src/data/gain_rules.py), shared by the experiments that compare other models or labels with the baselines.

The comparison of the baselines with hl_reg_wide on the PSNR gain is python -m baselines.evaluate (baselines/BASELINES.md).
"""
from pathlib import Path

import fisherrf_compare as fc  # sets the import paths and the complete-data folder

import numpy as np

from baselines.data import OLD_OUTPUT as OUTPUT, load_scores
from src.data.records import sample_key

OUT = Path(__file__).resolve().parent / "output"
LEARNED = ("pose", "pose_texture", "pose_hull", "lvsm", "pose_lvsm")
SIZES = {"2-3": (2, 3), "4-6": (4, 6), "8-15": (8, 15)}
VIN, VIN_RRI = OUTPUT / "vin_nbv/scores.pt", OUTPUT / "vin_nbv_rri/scores.pt"
# The 14 held-out views of the label: 8 cube corners and 6 cube faces.
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) / np.sqrt(3)
TEST_DIRECTIONS = np.concatenate((CORNERS, np.eye(3), -np.eye(3)))


def nearest_test_camera(samples):
    """Minus the angle between the candidate and its nearest evaluation camera."""
    centres = np.array([np.array(s.candidate_pose).reshape(4, 4)[:3, 3] for s in samples])
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    return -np.degrees(np.arccos(np.clip(centres @ TEST_DIRECTIONS.T, -1, 1))).min(1)


def saved_scores(path, samples, rows, split):
    """[seeds, rows] of a score file (baselines/data.py), or None without the file."""
    if not Path(path).is_file():
        print(f"No {path}: left out.")
        return None
    return load_scores(path, split, [sample_key(samples[i]) for i in rows], rules=None)
