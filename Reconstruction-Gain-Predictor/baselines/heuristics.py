"""Baselines without training: camera distance and unseen surface of the visual hull.

  farthest             distance from the candidate's camera centre to the nearest context camera
  nearest_test_camera  minus the angle to the nearest of the 14 evaluation cameras (a check, not a usable method)
  unseen_hull_pixels   share of the object's pixels in the candidate view that show surface no context view sees
  unseen_hull_surface  the unseen surface visible to the candidate as a share of the whole hull surface

The hull scores come from coverage.pt (coverage.py). A random choice needs no scores; evaluate.py adds it.
"""
import argparse

import numpy as np

from baselines.coverage import load_coverage
from baselines.data import OUTPUT, load_benchmark, save_action_scores
from baselines.geometry.hull import HULL_COLUMNS

HULL_SCORES = {"unseen_hull_pixels": "novel_pixel_fraction", "unseen_hull_surface": "novel_surface_fraction"}
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) / np.sqrt(3)
TEST_DIRECTIONS = np.concatenate((CORNERS, np.eye(3), -np.eye(3)))  # 8 cube corners and 6 cube faces


def centre(pose):
    return np.asarray(pose, float).reshape(4, 4)[:3, 3]


def farthest(samples):
    return np.array([min(np.linalg.norm(centre(p) - centre(s.candidate_pose)) for p in s.context_poses) for s in samples])


def nearest_test_camera(samples):
    centres = np.array([centre(s.candidate_pose) for s in samples])
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    return -np.degrees(np.arccos(np.clip(centres @ TEST_DIRECTIONS.T, -1, 1))).min(1)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    samples, indices, _ = load_benchmark()
    for score in (farthest, nearest_test_camera):
        save_action_scores(OUTPUT / score.__name__ / "scores.pt", samples, indices,
                           lambda rows: score([samples[i] for i in rows]))
    held_out = sorted(indices["validation"] + indices["test"])
    hull = load_coverage([samples[i] for i in held_out])["hull"]
    place = {i: j for j, i in enumerate(held_out)}
    for name, column in HULL_SCORES.items():
        save_action_scores(OUTPUT / name / "scores.pt", samples, indices,
                           lambda rows: hull[[place[i] for i in rows], HULL_COLUMNS.index(column)])


if __name__ == "__main__":
    main()
