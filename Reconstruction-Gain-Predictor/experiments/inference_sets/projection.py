"""PCA and standardization of the saved models, rebuilt from the training split -> output/projection.pt.

The training scripts only cached projected inputs (per_view_gain/output/inputs.pt), not the projections. This repeats
context_first.fit_pca / cv_tokens.pca on the same rows and checks that the result reproduces the cached inputs."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "per_view_gain"))

import view_labels  # sets the import paths and the complete-data folder

import torch

import run
from src.utils.file_io import atomic_save

INPUTS = HERE.parent / "per_view_gain/output/inputs.pt"
FILE = HERE / "output/projection.pt"
SUFFIX = {"da3": "", "dinov3": "_dinov3", "lvsm": "_lvsm"}
GEOMETRY = 30


def basis(x, dim):
    """Centre and top components [c, dim] of the rows of x."""
    x = x.double()
    centre = x.mean(0)
    x = x - centre
    return centre, torch.linalg.eigh(x.T @ x)[1][:, -dim:].flip(1)


def fit(train, everything, stored, dim):
    """Projection and scaling of one token block, signs taken from the stored inputs."""
    centre, vectors = basis(train, dim)
    mine = (everything.double() - centre) @ vectors
    vectors = vectors * torch.where((mine * stored).sum(0) < 0, -1., 1.)
    return centre, vectors


def project(x, parts):
    """x: list of token blocks [n, c]; parts: one (centre, vectors) per block."""
    return torch.cat([((block.double() - c) @ v).float() for block, (c, v) in zip(x, parts)], 1)


def main():
    torch.set_num_threads(8)
    inputs = torch.load(INPUTS, mmap=True, weights_only=True)
    cache = torch.load(run.DATA / "tokens-v3.pt", mmap=True, weights_only=True)
    index = {k: j for j, k in enumerate(cache["keys"])}
    row = torch.tensor([index[cache["action_keys"][k]] for k in inputs["identity"]])
    train = torch.tensor(inputs["ranked"]["train"])

    # Candidate features: hull, depth descriptor, DA3 tokens in the footprint (two layers) and of the context.
    context = cache["context_index"][row]
    geometry = torch.cat((cache["hull"][row], cache["geometry"][row]), 1).float()
    blocks = [cache["visible"][row, 0].float(), cache["visible"][row, 1].float(), cache["context_tokens"][context, -1].float()]
    stored = inputs["extra"][:, GEOMETRY:].split(64, 1)
    parts = [fit(b[train], b, s, 64) for b, s in zip(blocks, stored)]
    raw = torch.cat((geometry, project(blocks, parts)), 1)
    mean, std = raw[train].mean(0), raw[train].std(0, unbiased=False).clamp_min(1e-5)
    extra_error = ((raw - mean) / std - inputs["extra"]).abs().max()

    # Context views: one token per view and backbone.
    first = torch.full((len(inputs["views"]),), -1)
    first[inputs["context_of"].flip(0)] = torch.arange(len(row)).flip(0)
    training = torch.zeros(len(first), dtype=torch.bool)
    training[inputs["context_of"][train]] = True
    offsets, mask = cache["context_view_offsets"], inputs["view_mask"]
    cached = context[first]
    flat = torch.cat([torch.arange(int(offsets[c]), int(offsets[c + 1])) for c in cached])
    training = training[mask.nonzero()[:, 0]]
    stored = inputs["views"][mask][:, :192].split(64, 1)
    blocks = [cache[f"context_view_tokens{s}"][flat, -1].float() for s in SUFFIX.values()]
    view_parts = [fit(b[training], b, s, 64) for b, s in zip(blocks, stored)]
    raw = project(blocks, view_parts)
    view_mean, view_std = raw[training].mean(0), raw[training].std(0).clamp_min(1e-5)
    view_error = ((raw - view_mean) / view_std - inputs["views"][mask][:, :192]).abs().max()
    print(f"largest difference to the stored inputs, in standard deviations: candidate {extra_error:.1e}, views {view_error:.1e}")
    if max(extra_error, view_error) > 1e-2:
        raise ValueError("The rebuilt projection does not reproduce the inputs of the saved models.")
    atomic_save(dict(extra=dict(parts=parts, mean=mean, std=std),
                     views=dict(parts=view_parts, mean=view_mean, std=view_std)), FILE)


if __name__ == "__main__":
    main()
