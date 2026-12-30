"""Cache the foreground DA3 patch tokens of every context, PCA-reduced, for heads that attend to them.

DA3 runs once per context over all of its posed views, as in tokens.py, so every token has already
seen the other views of that context. The candidate is not an input. Kept patches are more than half
object (backbones/images.py, foreground). Layers 15 and 23 are unit-normalized and projected on PCA bases that are
fitted on a fixed random sample of training contexts. Two steps, both resumable:

  basis.pt          center [2, 1024], vectors [2, 1024, dim], std [2, dim], the spec and its identity
  shards/<id>/<context identity>.pt
      tokens [N, 2 * dim] (half, not standardized), patch [N] (row * 36 + column), view [N], views

The identity covers the spec only, not the code. Use a new output directory after changing what is computed.
--inputs is the file written by experiments/fastgs_ijkl_split/patch_attention.py inputs. It names the
contexts to extract and which of them are training contexts.
"""
import argparse
import fcntl
from pathlib import Path
import random
import time

import torch

from lvsm_features import context_identity
from src.data.records import digest
from src.data.splits import load_actions
from src.utils.file_io import atomic_save, file_sha256, image_hashes
from src.models.backbones.da3 import Extractor, SOURCE_REV, WEIGHTS, WEIGHTS_SHA
from src.models.backbones.images import foreground

LAYERS = (15, 23)
PATCH = 14
RESOLUTION = 504
SIDE = RESOLUTION // PATCH


def context_patches(network, sample, device):
    """Unit foreground tokens [layers, N, C] on the device with their patch and view indices."""
    out = network.run(sample, RESOLUTION, LAYERS)
    cells = foreground(out["masks"], SIDE)
    tokens = torch.nn.functional.normalize(out["tokens"].to(device).float(), dim=-1)
    if tokens.shape[:4] != (len(LAYERS), len(sample.image_paths), SIDE, SIDE):
        raise ValueError(f"Unexpected DA3 token shape {tuple(tokens.shape)}")
    view, row, column = cells.nonzero().T
    return tokens[:, view, row, column], (row * SIDE + column).short(), view.to(torch.uint8)


def fit_basis(batches, dim):
    """PCA per layer over an iterable of [layers, N, C] token blocks: center, vectors and component stds."""
    count, total, second = 0, 0., 0.
    for tokens in batches:
        tokens = tokens.double()
        count += tokens.shape[1]
        total = total + tokens.sum(1)
        second = second + tokens.transpose(1, 2) @ tokens
    center = total / count
    covariance = second / count - center[:, :, None] * center[:, None]
    values, vectors = torch.linalg.eigh(covariance)
    return dict(center=center.float(), vectors=vectors[..., -dim:].flip(-1).float(),
                std=values[:, -dim:].flip(-1).clamp_min(1e-12).sqrt().float())


def project(tokens, basis):
    """[layers, N, C] -> [N, layers * dim]."""
    reduced = (tokens - basis["center"][:, None]) @ basis["vectors"]
    return reduced.transpose(0, 1).flatten(1)


def extract(network, contexts, training, output, spec, device):
    """contexts {identity: sample}, training identities. Writes basis.pt and the missing shards."""
    identity = digest(spec)
    path = output / "basis.pt"
    if path.is_file():
        basis = torch.load(path, map_location="cpu", weights_only=True)
        if basis["identity"] != identity:
            raise ValueError(f"{path} belongs to another configuration. Choose another output directory.")
    else:
        sample = random.Random(0).sample(sorted(training), min(spec["basis_contexts"], len(training)))
        started = time.perf_counter()
        basis = fit_basis((context_patches(network, contexts[c], device)[0] for c in sample), spec["dim"])
        basis.update(identity=identity, spec=spec)
        atomic_save(basis, path)
        print(f"PCA basis from {len(sample)} training contexts in {time.perf_counter() - started:.0f}s", flush=True)
    basis = {k: v.to(device) if torch.is_tensor(v) else v for k, v in basis.items()}
    folder = output / "shards" / identity
    missing = [c for c in contexts if not (folder / f"{c}.pt").is_file()]
    print(f"{len(contexts) - len(missing)} of {len(contexts)} contexts already cached", flush=True)
    started = time.perf_counter()
    for i, c in enumerate(missing, 1):
        tokens, patch, view = context_patches(network, contexts[c], device)
        reduced = project(tokens, basis)
        if not torch.isfinite(reduced).all():
            raise ValueError(f"Nonfinite patch tokens for context {c}")
        atomic_save(dict(tokens=reduced.half(), patch=patch, view=view, views=len(contexts[c].image_paths)),
                    folder / f"{c}.pt")
        if i % 100 == 0 or i == len(missing):
            print(f"[{i}/{len(missing)}] {time.perf_counter() - started:.0f}s", flush=True)
    return identity


def load_patches(directory, identities, device):
    """Standardized tokens of the given contexts, concatenated in order, with offsets [C + 1]."""
    directory = Path(directory)
    basis = torch.load(directory / "basis.pt", map_location="cpu", weights_only=True)
    folder = directory / "shards" / basis["identity"]
    absent = [c for c in identities if not (folder / f"{c}.pt").is_file()]
    if absent:
        raise ValueError(f"{len(absent)} of {len(identities)} contexts have no patch tokens in {folder}.")
    std = basis["std"].flatten()
    parts = []
    for c in identities:
        shard = torch.load(folder / f"{c}.pt", map_location="cpu", weights_only=True)
        parts.append(((shard["tokens"].float() / std).half(), shard["patch"].long(), shard["view"].long(),
                      shard["views"]))
    counts = torch.tensor([len(p[0]) for p in parts])
    tokens = torch.empty(int(counts.sum()), len(std), dtype=torch.half, device=device)
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))
    for j, part in enumerate(parts):
        tokens[offsets[j]:offsets[j + 1]] = part[0].to(device)
    return dict(tokens=tokens, patch=torch.cat([p[1] for p in parts]).to(device),
                view=torch.cat([p[2] for p in parts]).to(device), offsets=offsets.to(device),
                views=torch.tensor([p[3] for p in parts]), identity=basis["identity"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--views-root", type=Path, help="Rebase image paths to a staged views directory")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True, help="Directory provisioned by prepare.sh")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dim", type=int, default=128, help="PCA components kept per layer")
    parser.add_argument("--basis-contexts", type=int, default=512)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        parser.error("CUDA extraction needs a bf16-capable GPU.")
    if file_sha256(args.runtime / "model/model.safetensors") != WEIGHTS_SHA:
        raise ValueError(f"{WEIGHTS} checksum mismatch. Run cluster/prepare.sh.")
    inputs = torch.load(args.inputs, map_location="cpu", weights_only=True)
    wanted = inputs["contexts"]
    training = {wanted[c] for c in inputs["context_of"][inputs["indices"]["train"]].unique().tolist()}
    spec = dict(backbone=WEIGHTS, source_revision=SOURCE_REV, checkpoint_sha256=WEIGHTS_SHA, layers=list(LAYERS),
                resolution=RESOLUTION, dim=args.dim, basis_contexts=args.basis_contexts,
                training=digest(sorted(training)), precision="cuda-bf16" if args.device == "cuda" else "cpu-fp32")
    samples = load_actions(args.dataset, args.views_root)
    print(f"{len(samples)} actions. Hashing images.", flush=True)
    hashes = image_hashes(samples)
    found = {context_identity(s, hashes): s for s in samples}
    absent = [c for c in wanted if c not in found]
    if absent:
        raise ValueError(f"The manifest misses {len(absent)} of {len(wanted)} contexts (images or cameras differ).")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".patches.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        extract(Extractor(args.runtime, args.device), {c: found[c] for c in wanted}, training, args.output, spec,
                args.device)


if __name__ == "__main__":
    main()
