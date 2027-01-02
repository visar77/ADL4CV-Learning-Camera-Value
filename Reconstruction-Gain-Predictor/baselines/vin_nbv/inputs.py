"""Workstation step: labels, candidate cameras and the cohort split for the cluster -> vin-inputs-rules.pt.

Follows src/data/gain_rules.py: candidates below 0 dB are dropped and the redundant views are added for the fit. With
--for-rri: every reconstructed candidate and no redundant views -> vin-inputs.pt, which the RRI target needs."""
import argparse
import json
from pathlib import Path

import torch

from baselines.data import DATA, ROOT, load_benchmark, load_labelled
from lvsm_features import context_identity, feature_identity
from src.data.batches import collate_cameras
from src.data.fibonacci_jitter import FibonacciJitter
from src.data.gain_rules import RULES
from src.data.records import digest, sample_key
from src.utils.file_io import atomic_save, image_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--for-rri", action="store_true")
    parser.add_argument("--output", type=Path, help="Default: see above, in the data folder")
    args = parser.parse_args()
    if args.for_rri:
        samples, indices, gains = load_benchmark(drop_negative=False)
        fitted = indices
    else:
        samples, fitted, indices, gains = load_labelled()
    output = args.output or DATA / ("vin-inputs.pt" if args.for_rri else "vin-inputs-rules.pt")
    hashes = image_hashes(samples)
    context_keys = [context_identity(s, hashes) for s in samples]
    contexts = list(dict.fromkeys(context_keys))
    place = {c: j for j, c in enumerate(contexts)}
    keys = [sample_key(s) for s in samples]
    objects = {o: i for i, o in enumerate(sorted({s.scene_id for s in samples}))}
    sweep = json.loads((DATA / "split.json").read_text())["sweep_by_object"]
    scene = samples[0].scene_id
    directions = FibonacciJitter._lattice_poses(ROOT / "data/fastgs-all/hf" / sweep[scene] / "current/views", scene)[:, :3, 2]
    candidates = collate_cameras(samples)["candidate_pose"]
    data = dict(identity=digest([keys, [feature_identity(s, hashes) for s in samples], gains.tolist()]), keys=keys,
                contexts=contexts, context_of=torch.tensor([place[c] for c in context_keys]),
                views=torch.tensor([len(s.context_poses) for s in samples]), gains=gains,
                object_of=torch.tensor([objects[s.scene_id] for s in samples]), poses=candidates.reshape(-1, 4, 4).float(),
                camera_ids=FibonacciJitter(directions).lattice_ids(candidates), directions=directions,
                intrinsics=torch.tensor([s.candidate_intrinsics for s in samples], dtype=torch.float32),
                indices={k: torch.tensor(v) for k, v in indices.items()})
    if not args.for_rri:
        data.update(rules=RULES, fitted={k: torch.tensor(v) for k, v in fitted.items()})
    owners = {k: set(data["object_of"][v].tolist()) for k, v in data["indices"].items()}
    if any(owners[a] & owners[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("An object occurs in two splits.")
    atomic_save(data, output)
    print(f"{output}: {len(samples)} actions, {len(contexts)} contexts")


if __name__ == "__main__":
    main()
