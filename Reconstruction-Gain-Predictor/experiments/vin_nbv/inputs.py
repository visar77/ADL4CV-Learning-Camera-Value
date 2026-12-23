"""Workstation step: labels, candidate cameras and the cohort split for the cluster -> vin-inputs.pt.

Reuses the context identities of patch-inputs.pt after checking that they belong to the same actions and labels.
Labels are signed 14-view PSNR gains in dB (signed_gains), not the relative psnr_gain field of the manifest.
"""
import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "fastgs_ijkl_split")]
os.environ.setdefault("FASTGS_IJKL_DATA", str(HERE.parents[1] / "data/fastgs-ijkl-full"))

import torch

import run
from src.data.records import digest, sample_key, signed_gains
from src.utils.file_io import atomic_save


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=run.DATA / "vin-inputs.pt")
    args = parser.parse_args()
    samples = run.load_actions(run.DATA / "view14.jsonl")
    gains = signed_gains(samples)
    indices, _ = run.split_indices(samples)
    patches = torch.load(run.DATA / "patch-inputs.pt", weights_only=True)
    if digest([[sample_key(s) for s in samples], patches["keys"], gains.tolist()]) != patches["identity"]:
        raise ValueError("patch-inputs.pt belongs to other actions or labels.")
    run.STATE.update(samples=samples, indices=indices)
    cameras = run.jitter_state()
    objects = {o: i for i, o in enumerate(sorted({s.scene_id for s in samples}))}
    data = dict(identity=patches["identity"], contexts=patches["contexts"], context_of=patches["context_of"],
                views=patches["views"], gains=gains, object_of=torch.tensor([objects[s.scene_id] for s in samples]),
                poses=cameras["candidate_pose"].float(), camera_ids=cameras["candidate_ids"],
                directions=cameras["directions"],
                intrinsics=torch.tensor([s.candidate_intrinsics for s in samples], dtype=torch.float32),
                indices={k: torch.tensor(v) for k, v in indices.items()})
    owners = {k: set(data["object_of"][v].tolist()) for k, v in data["indices"].items()}
    if any(owners[a] & owners[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("An object occurs in two splits.")
    atomic_save(data, args.output)
    print(f"{args.output}: {len(samples)} actions, {len(data['contexts'])} contexts, "
          f"{args.output.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
