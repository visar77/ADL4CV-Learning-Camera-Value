"""Workstation step: base and candidate cameras of every action, for labels.py -> rri-inputs.json."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "fastgs_ijkl_split")]
os.environ.setdefault("FASTGS_IJKL_DATA", str(HERE.parents[1] / "data/fastgs-ijkl-full"))

import torch

import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=run.DATA / "rri-inputs.json")
    args = parser.parse_args()
    samples = run.load_actions(run.DATA / "view14.jsonl")
    vin = torch.load(run.DATA / "vin-inputs.pt", weights_only=True)
    if vin["gains"].tolist() != run.signed_gains(samples).tolist():
        raise ValueError("vin-inputs.pt belongs to other actions.")
    sweep = json.loads((run.DATA / "split.json").read_text())["sweep_by_object"]
    objects = {}
    for i, s in enumerate(samples):
        entry = objects.setdefault(s.scene_id, dict(sweep=sweep[s.scene_id], actions=[]))
        entry["actions"].append([i, [int(Path(p).stem) for p in s.context_image_paths], int(vin["camera_ids"][i])])
    args.output.write_text(json.dumps(dict(identity=vin["identity"], actions=len(samples), objects=objects)))
    print(f"{args.output}: {len(samples)} actions of {len(objects)} objects, {args.output.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
