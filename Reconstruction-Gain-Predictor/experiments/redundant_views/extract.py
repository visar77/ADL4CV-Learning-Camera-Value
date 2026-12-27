"""Cluster step: DA3 features of the redundant candidates -> redundant-tokens.pt.

A redundant candidate repeats a camera of its own context. Its gain is 0 dB by definition: the renderer
aliases it to the base, nothing was trained. tokens-v3.pt has no features for them. This runs the same code
(da3_geometry/tokens.py, DA3 only) on them, plus one retrained candidate per context, which fit_redundant.py compares
with tokens-v3.pt. No label is read. Finished chunks of contexts are kept, so the same command resumes.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from da3_geometry import tokens
from da3_geometry.backbone import Extractor, WEIGHTS_SHA
from lvsm_features import context_identity, feature_identity
from src.data.records import deduplicate_samples, digest, sample_key
from src.utils.file_io import atomic_save, file_sha256, image_hashes
from src.utils.manifest import load_manifest

FIELDS = ("visible", "geometry", "hull")
CHUNK = 100


def implementation():
    """The implementation digest of tokens.py, stored in the spec of tokens-v3.pt."""
    folder = Path(tokens.__file__).parent
    return digest([file_sha256(folder / n) for n in ("tokens.py", "hull.py", "texture.py", "geometry.py", "backbone.py")])


def select(samples):
    """[(redundant samples, one retrained sample)] per context that has both."""
    groups = defaultdict(lambda: ([], []))
    for s in samples:
        groups[s.scene_id, s.context_image_paths, s.context_poses][s.label_kind != "redundancy_control"].append(s)
    return [(deduplicate_samples(red), min(real, key=sample_key)) for red, real in groups.values() if red and real]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--views-root", type=Path)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="folder for the chunks and redundant-tokens.pt")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resolution", type=int, default=504)
    parser.add_argument("--limit", type=int, help="only this many contexts (smoke test)")
    args = parser.parse_args()
    if args.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        parser.error("Needs a GPU with bf16.")
    if file_sha256(args.runtime / "model/model.safetensors") != WEIGHTS_SHA:
        parser.error("DA3 checksum mismatch. Run da3_geometry/prepare.sh.")
    contexts = select(load_manifest(args.dataset, views_root=args.views_root))[:args.limit]
    print(f"{len(contexts)} contexts, {sum(len(r) for r, _ in contexts)} redundant candidates", flush=True)
    spec = dict(implementation=implementation(), resolution=args.resolution,
                precision="cuda-bf16" if args.device == "cuda" else "cpu-fp32")
    network, parts = None, []
    for start in range(0, len(contexts), CHUNK):
        chunk = contexts[start:start + CHUNK]
        wanted = digest([spec, [sorted(map(sample_key, (*red, real))) for red, real in chunk]])
        path = args.output / "chunks" / f"{wanted}.pt"
        if not path.is_file():
            network = network or Extractor(args.runtime, args.device)
            hashes = image_hashes([real for _, real in chunk])
            rows = {}
            for red, real in chunk:
                candidates = {feature_identity(s, hashes): s for s in (*red, real)}
                shard = tokens.context_rows(network, {}, candidates, args.resolution, args.device, ("da3",))["da3"]
                tokens.check_shard("da3", shard, candidates)
                for key, s in candidates.items():
                    rows[key] = {f: shard["rows"][key][f].clone() for f in FIELDS} | {
                        "redundant": s.label_kind == "redundancy_control", "context": context_identity(s, hashes)}
            atomic_save(rows, path)
        parts.append(torch.load(path, weights_only=True))
        print(f"{min(start + CHUNK, len(contexts))}/{len(contexts)} contexts", flush=True)
    rows = {k: v for part in parts for k, v in part.items()}
    keys = sorted(rows)
    atomic_save(dict(spec=spec, keys=keys, redundant=torch.tensor([rows[k]["redundant"] for k in keys]),
                     **{f: torch.stack([rows[k][f] for k in keys]) for f in FIELDS}), args.output / "redundant-tokens.pt")
    print(f"Done: {args.output / 'redundant-tokens.pt'}, {len(keys)} rows")


if __name__ == "__main__":
    main()
