"""DINOv3 encodings of the candidate images, for the oracle arm that sees the candidate view (balanced_tiers.py).

Every image a scored candidate camera would capture (views/<object>/images/train/<camera>.png of the sweep run
folders) is encoded exactly like a context view in tokens.py v3: DINOv3 ViT-L/16 at 512 px on its own, unit
tokens of layers 12 and 24, then per_view_context gives the foreground-mean token per layer, the last-layer
tokens foreground-pooled to 4x4 and each cell's foreground fraction. DINOv3 sees one image at a time, so these
encodings lie in the same space as the cached context-view encodings, and an image that is also a context view
somewhere gets the same encoding (fastgs_ijkl_split checks this on the overlap).

Object names are unique across sweeps, so an image is keyed "<object>\\x1f<camera>". One shard per sweep under
--output (resumable), merged into --output/candidate-dinov3.pt at the end.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import torch

from cluster.all_sweeps_manifest import SWEEPS
from src.features.tokens import checkpoint_spec, view_context_shard
from src.models.backbones.dinov3 import DinoV3

BATCH = 16
FORMAT = "fastgs_candidate_dinov3_v1"


def candidate_images(run_root):
    """{key: image path} of every camera added by a completed base-plus-one reconstruction."""
    images = {}
    for path in sorted((run_root / "results").glob("*/*/results.json")):
        scene = path.parent.parent.name
        runs = json.loads(path.read_text()).get("reconstructions", {})
        if "base" not in runs:
            continue
        base = set(runs["base"]["train_lattice_indices"])
        for name, run in runs.items():
            new = set(run.get("train_lattice_indices", ())) - base
            if name != "base" and run.get("status") == "complete" and len(new) == 1:
                camera = new.pop()
                images[f"{scene}\x1f{camera}"] = run_root / "views" / scene / "images" / "train" / f"{camera:03d}.png"
    return images


def encode(model, images):
    keys = sorted(images)
    tokens, grid, fraction = [], [], []
    for start in range(0, len(keys), BATCH):
        part = keys[start:start + BATCH]
        out, foreground = model(SimpleNamespace(image_paths=[images[k] for k in part]))
        shard = view_context_shard(out, foreground)
        tokens.append(shard["tokens"])
        grid.append(shard["grid"])
        fraction.append(shard["grid_foreground"])
    return dict(keys=keys, tokens=torch.cat(tokens), grid=torch.cat(grid), grid_foreground=torch.cat(fraction))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scratch", type=Path, default=Path(f"/scratch/vc15/{os.environ.get('USER', '')}"))
    parser.add_argument("--runtime", type=Path, required=True, help="DA3 runtime prepared with dinov3")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = DinoV3(args.runtime, args.device)
    spec = checkpoint_spec("dinov3", args.runtime)
    shards, incomplete = [], []
    for sweep in SWEEPS:
        target = args.output / f"{sweep}.pt"
        shards.append(target)
        if target.is_file():
            continue
        images = candidate_images(args.scratch / sweep)
        missing = [str(p) for p in images.values() if not p.is_file()]
        if missing:
            incomplete.append(sweep)
            print(f"{sweep}: skipped, {len(missing)} of {len(images)} images missing, e.g. {missing[0]}", flush=True)
            continue
        if not images:
            incomplete.append(sweep)
            print(f"{sweep}: skipped, no results under {args.scratch / sweep}", flush=True)
            continue
        started = time.monotonic()
        shard = encode(model, images)
        torch.save(shard, str(target) + ".part")
        os.replace(str(target) + ".part", target)
        print(f"{sweep}: {len(images)} images in {time.monotonic() - started:.0f}s", flush=True)
    if incomplete:
        raise SystemExit(f"Not merged, incomplete sweeps: {', '.join(incomplete)}. The others are saved.")
    parts = [torch.load(p, weights_only=True) for p in shards]
    keys = [k for p in parts for k in p["keys"]]
    if len(set(keys)) != len(keys):
        raise SystemExit("An image key occurs in two sweeps")
    merged = dict(format=FORMAT, backbone=spec, keys=keys,
                  **{name: torch.cat([p[name] for p in parts]) for name in ("tokens", "grid", "grid_foreground")})
    torch.save(merged, args.output / "candidate-dinov3.pt")
    print(f"{len(keys)} candidate images -> {args.output / 'candidate-dinov3.pt'}", flush=True)


if __name__ == "__main__":
    main()
