"""Workstation step: base and candidate cameras of every action, for labels.py -> rri-inputs.json."""
import argparse
import json
from pathlib import Path

import torch

from baselines.data import DATA, load_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vin-inputs", type=Path, default=DATA / "vin-inputs.pt")
    parser.add_argument("--output", type=Path, default=DATA / "rri-inputs.json")
    args = parser.parse_args()
    samples, _, gains = load_benchmark(drop_negative=False)  # the RRI has its own labels
    vin = torch.load(args.vin_inputs, weights_only=True)
    if vin["gains"].tolist() != gains.tolist():
        raise ValueError(f"{args.vin_inputs} belongs to other actions.")
    sweep = json.loads((DATA / "split.json").read_text())["sweep_by_object"]
    objects = {}
    for i, s in enumerate(samples):
        entry = objects.setdefault(s.scene_id, dict(sweep=sweep[s.scene_id], actions=[]))
        entry["actions"].append([i, [int(Path(p).stem) for p in s.context_image_paths], int(vin["camera_ids"][i])])
    args.output.write_text(json.dumps(dict(identity=vin["identity"], actions=len(samples), objects=objects)))
    print(f"{args.output}: {len(samples)} actions of {len(objects)} objects")


if __name__ == "__main__":
    main()
