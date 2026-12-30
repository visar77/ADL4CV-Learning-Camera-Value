"""Coarse local version of patch_attention.py: the camera token attends to the cached 4x4 grid tokens.

Every context view gives up to 16 tokens, the foreground means of 9x9 (DA3), 8x8 (DINOv3) or 16x16
(LVSM) last-layer patches, from tokens.py v3. Cells without foreground are dropped. Each token is
reduced to 128 PCA components (fitted on the cells of training contexts, standardized) and carries the
ray through its cell centre in the candidate frame. Head and recipe are those of patch_attention.py,
except that training keeps every token, because small contexts only have about a dozen.

  grid_rays                         control: rays of the DA3 cells without token content
  grid_da3, grid_dinov3, grid_lvsm  rays plus the tokens of one backbone

DA3 and LVSM tokens have seen the other context views; DINOv3 encodes each image on its own.
Runs on the CPU with patch-inputs.pt (patch_attention.py inputs), then scores like patch_attention.py.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path

import torch

import patch_attention as pa
from src.data import pose_jitter
from src.features import loading
from src.features.loading import fit_pca
from src.features.patch_tokens import SIDE
from src.features.tokens import VIEW_GRID
from src.data.records import digest
from src.data.splits import load_actions

BACKBONES = {"grid_rays": "da3", "grid_da3": "da3", "grid_dinov3": "dinov3", "grid_lvsm": "lvsm"}
DIM = 128
STATE = {}

pa.ARMS = {arm: (arm != "grid_rays", False) for arm in BACKBONES}
pa.PAIRS = [(a, "grid_rays") for a in BACKBONES if a != "grid_rays"]
pa.PAIRS += [("grid_da3", "grid_dinov3"), ("grid_lvsm", "grid_dinov3"), ("grid_da3", "grid_lvsm")]
pa.REFERENCES = (*pa.REFERENCES, ("base", "pose_dino"), ("base", "pose_lvsmtok"))
pa.RECIPE["keep_patches"] = 1.


def grid_patches(block, views, training, name):
    """The non-empty cells of all context views in the layout of patch_tokens.load_patches."""
    owner = torch.repeat_interleave(torch.arange(len(views)), views)
    within = torch.cat([torch.arange(v) for v in views.tolist()])
    used = block["grid_foreground"] > 0
    bare = torch.zeros(len(views), dtype=torch.long).index_add_(0, owner, used.sum(1)) == 0
    used |= bare[owner][:, None]  # a context without any foreground keeps all of its cells
    view, cell = used.nonzero().T
    reduced = fit_pca(block["grid"][view, cell], training[owner[view]], DIM)
    reduced = reduced / reduced[training[owner[view]]].std(0).clamp_min(1e-6)
    counts = torch.bincount(owner[view], minlength=len(views))
    # Index of the 36x36 patch whose centre is the cell centre, so patch_rays applies unchanged.
    k = SIDE // VIEW_GRID
    row, column = cell // VIEW_GRID * k + k // 2, cell % VIEW_GRID * k + k // 2
    return dict(tokens=reduced, patch=row * SIDE + column, view=within[view], views=views,
                offsets=torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0))),
                identity=digest(["grid-attention-v1", name, DIM]))


def run_fit(job):
    arm, scheme, seed, output = job
    torch.set_num_threads(1)
    pa.fit(arm, scheme, seed, {**STATE["data"], "patches": STATE["patches"][BACKBONES[arm]]}, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_score_options(parser)
    parser.add_argument("--epochs", type=int, default=pa.RECIPE["epochs"])
    parser.add_argument("--workers", type=int, default=12)
    pose_jitter.add_option(parser)
    args = parser.parse_args()
    pa.RECIPE["epochs"], pa.RECIPE["pose_jitter"] = args.epochs, args.pose_jitter
    torch.set_num_threads(4)
    data = torch.load(args.inputs, map_location="cpu", weights_only=True)
    data["extra"], data["tokens"] = torch.zeros(len(data["views"]), 0), None
    samples = load_actions(pa.DATA / "view14.jsonl")
    cached = loading.load_view_contexts(args.tokens, samples, range(len(samples)), grid=True)
    if not torch.equal(cached["context_of"], data["context_of"]) or not torch.equal(
            cached["views"][data["context_of"]], data["views"]):
        raise ValueError("The grid cache and patch-inputs.pt disagree on the contexts.")
    training = torch.zeros(len(data["contexts"]), dtype=torch.bool)
    training[data["context_of"][data["indices"]["train"]]] = True
    STATE["patches"] = {name: grid_patches(cached[name], cached["views"], training, name)
                        for name in sorted(set(BACKBONES.values()))}
    STATE["data"] = data
    for name, patches in STATE["patches"].items():
        counts = patches["offsets"].diff()
        print(f"{name}: {len(patches['tokens'])} tokens, per context {int(counts.min())} to {int(counts.max())}", flush=True)
    del cached, samples
    torch.set_num_threads(1)
    jobs = [(a, s, seed, args.run) for seed in pa.SEEDS for a in BACKBONES for s in pa.SCHEMES]
    jobs = [j for j in jobs if not (args.run / j[0] / j[1] / f"seed{j[2]}.pt").is_file()]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(run_fit, j) for j in jobs]):
            future.result()
    STATE.clear()
    torch.set_num_threads(4)
    pa.score(args)


if __name__ == "__main__":
    main()
