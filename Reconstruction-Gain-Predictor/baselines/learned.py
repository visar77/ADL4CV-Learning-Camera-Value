"""Small trained heads: camera poses alone, or with coverage, texture or LVSM features.

  pose          relative context cameras, encoded per view and pooled
  pose_texture  pose + 8 image texture statistics (coverage.pt)
  pose_hull     pose + 10 visual hull and 20 projected DA3 depth features (coverage.pt)
  lvsm          MLP on the LVSM embedding of the candidate camera (lvsm-features.pt, from lvsm_features.py)
  pose_lvsm     pose + the same embedding

Each predicts one of the six classes of src/data/gain_rules.py: redundant views (0 dB), 0-.25, .25-.5, .5-1, 1-2 and > 2 dB.
Candidates below 0 dB are dropped. Candidates are ranked by the expected class. The epoch with the lowest validation
RPS, redundant views included, is kept. Needs redundant-coverage.pt (redundant_coverage.py), which exists for data/fastgs-ijkl-full only.
Features stay those of the true cameras, only the poses are jittered. experiments/gain_rules/train_jittered.py trains the same heads
on jittered features and the larger data.
Fits that exist are skipped. Output: <OUTPUT>/<arm>/seed<S>.pt, scores.pt and classes.pt
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from baselines.coverage import load_coverage
from baselines.data import DATA, OUTPUT, ROOT, SEEDS, load_labelled, save_action_scores, save_classes
from lvsm_features import FeatureStore
from src.data.batches import collate_cameras
from src.data.fibonacci_jitter import FibonacciJitter
from src.data.gain_rules import CLASSES, CUTOFFS, RULES, classes
from src.models.classifier import classification_loss, decode_probabilities, ranked_probability_score
from src.models.heads import PoseGainHead
from src.utils.file_io import atomic_save
from src.utils.geometry import RELATIVE_POSE_DIM, relative_camera_poses
from src.utils.scoring import classifier_inputs
from train import SCHEDULER_OPTIONS, fit_classifier

ARMS = ("pose", "pose_texture", "pose_hull", "lvsm", "pose_lvsm")
HIDDEN, DROPOUT = 32, .2
EPOCHS, BATCH, SMOOTHING = 100, 128, .1
JITTER_CHUNK = 128
STATE = {}


def feature_blocks(arms, samples):
    """Features besides the camera poses, one [actions, D] block per arm."""
    blocks = {}
    if {"pose_texture", "pose_hull"} & set(arms):
        count = STATE["candidates"]
        parts = load_coverage(samples[:count]), load_coverage(samples[count:], DATA / "redundant-coverage.pt")
        coverage = {name: torch.cat([part[name] for part in parts]) for name in parts[0]}
        blocks["pose_texture"] = coverage["texture"]
        blocks["pose_hull"] = torch.cat((coverage["hull"], coverage["geometry"]), 1)
    if {"lvsm", "pose_lvsm"} & set(arms):
        blocks["lvsm"] = blocks["pose_lvsm"] = FeatureStore(DATA / "lvsm-features.pt").matrix(samples)
    return blocks


def inputs(arm):
    """Standardized features followed by the relative poses, and the number of features."""
    block, training = STATE["blocks"].get(arm), STATE["indices"]["train"]
    if block is None:
        return STATE["poses"], 0
    training = [i for i in training if i < STATE["candidates"]]  # scaled on the reconstructed candidates only
    block = (block - block[training].mean(0)) / block[training].std(0, unbiased=False).clamp_min(1e-5)
    return (block if arm == "lvsm" else torch.cat((block, STATE["poses"]), 1)), block.shape[1]


def build(arm, dimension):
    """The head and its output layer."""
    if arm == "lvsm":
        head = nn.Sequential(nn.Linear(dimension, HIDDEN), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(HIDDEN, CLASSES))
        return head, head[-1]
    head = PoseGainHead(dimension, DROPOUT, HIDDEN, output_dim=CLASSES)
    return head, head.correction[-1]


def camera_state(samples):
    """What the pose jitter needs: all cameras, their lattice indices and the lattice directions."""
    split = json.loads((DATA / "split.json").read_text())
    scene = samples[0].scene_id
    views = ROOT / "data/fastgs-all/hf" / split["sweep_by_object"][scene] / "current/views"
    directions = FibonacciJitter._lattice_poses(views, scene)[:, :3, 2]
    cameras, lattice = collate_cameras(samples), FibonacciJitter(directions)
    return dict(directions=directions, mask=cameras["mask"],
                context=cameras["context_poses"].reshape(len(samples), -1, 4, 4),
                candidate=cameras["candidate_pose"].reshape(-1, 4, 4),
                context_ids=lattice.lattice_ids(cameras["context_poses"], cameras["mask"]),
                candidate_ids=lattice.lattice_ids(cameras["candidate_pose"]))


def jittered_epochs(features, radius, seed):
    """Per epoch, training inputs whose lattice cameras are rotated by up to radius lattice radii."""
    cameras, training = STATE["cameras"], torch.tensor(STATE["indices"]["train"])
    jitter = FibonacciJitter(cameras["directions"], 90., .5 * radius)
    width = cameras["mask"].shape[1] * (RELATIVE_POSE_DIM + 1)

    def draw(epoch):
        out = features[training].clone()
        order = torch.randperm(len(training), generator=torch.Generator().manual_seed(seed * 1000003 + epoch))
        for step, part in enumerate(order.split(JITTER_CHUNK)):
            rows, rotation = training[part], jitter.rotations(seed, epoch * 1000 + step)[0]
            turn = torch.eye(4).repeat(len(rotation), 1, 1)
            turn[:, :3, :3] = rotation
            mask, context = cameras["mask"][rows], cameras["context"][rows]
            context = torch.where(mask[..., None, None], turn[cameras["context_ids"][rows]] @ context, context)
            candidate = turn[cameras["candidate_ids"][rows]] @ cameras["candidate"][rows]
            out[part, -width:] = relative_camera_poses(context, candidate, mask).flatten(1)
        return out, {"cap_radii": radius}
    return draw


def fit(arm, seed, radius, path):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    features, dimension = inputs(arm)
    model, output_layer = build(arm, dimension)
    with torch.no_grad():
        output_layer.bias.copy_(STATE["log_prior"])

    def loss(logits, levels):
        if model.training:
            return classification_loss(logits, levels, "softmax-ce", label_smoothing=SMOOTHING)
        return ranked_probability_score(logits.softmax(dim=1), levels)

    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".log").open("w") as log, redirect_stdout(log):
        state, epoch, rps, _ = fit_classifier(
            model, features, STATE["levels"], STATE["indices"]["train"], STATE["indices"]["validation"],
            optimizer=optimizer, scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **SCHEDULER_OPTIONS),
            loss_fn=loss, epochs=EPOCHS, batch_size=BATCH, generator=torch.Generator().manual_seed(seed),
            writer=SimpleNamespace(add_scalar=lambda *_: None),
            epoch_inputs=jittered_epochs(features, radius, seed) if radius and arm != "lvsm" else None)
    atomic_save(dict(model=state, epoch=epoch, validation_rps=rps, pose_jitter=radius, rules=RULES, cutoffs=CUTOFFS), path)
    return arm, seed, epoch, rps


@torch.no_grad()
def predict(arm, folder, rows, value="expected_tier"):
    """[seeds, actions]: the expected class, or with value="tier" the most probable one."""
    features, dimension = inputs(arm)
    model = build(arm, dimension)[0].eval()
    out = []
    for seed in SEEDS:
        model.load_state_dict(torch.load(folder / f"seed{seed}.pt", weights_only=True)["model"])
        out.append(getattr(decode_probabilities(model(features[rows]), STATE["representatives"]), value))
    return torch.stack(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Holds one folder per arm")
    parser.add_argument("--pose-jitter", type=float, default=.5,
                        help="Cap of the training pose jitter in lattice radii, 0 to 1 (default .5, lvsm has none)")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not 0 <= args.pose_jitter <= 1:
        parser.error("The pose jitter must be between 0 and 1 lattice radii.")
    torch.set_num_threads(4)
    samples, indices, candidates, gains = load_labelled()
    training, levels = indices["train"], classes(gains)
    STATE["candidates"] = sum(map(len, candidates.values()))
    counts = torch.bincount(levels[training], minlength=CLASSES)
    prior = counts.float() + .5
    STATE.update(indices=indices, levels=levels, log_prior=(prior / prior.sum()).log(), poses=classifier_inputs(samples),
                 representatives=torch.stack([gains[training][levels[training] == k].mean() for k in range(CLASSES)]),
                 blocks=feature_blocks(args.arms, samples))
    jobs = []
    for arm in args.arms:
        for seed in SEEDS:
            path = args.output / arm / f"seed{seed}.pt"
            if not path.is_file():
                jobs.append((arm, seed, args.pose_jitter, path))
            elif (used := torch.load(path, weights_only=True).get("pose_jitter", 0.)) != args.pose_jitter:
                raise ValueError(f"{path} was trained with pose jitter {used:g}. Choose another --output.")
    if args.pose_jitter and jobs:
        STATE["cameras"] = camera_state(samples)
    if jobs:
        torch.set_num_threads(1)
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            for future in as_completed([pool.submit(fit, *job) for job in jobs]):
                print("{} seed {}: best epoch {}, validation RPS {:.4f}".format(*future.result()), flush=True)
    for arm in args.arms:
        folder = args.output / arm
        save_action_scores(folder / "scores.pt", samples, candidates, lambda rows: predict(arm, folder, rows))
        save_classes(folder / "classes.pt", samples, indices, lambda rows: predict(arm, folder, rows, "tier"))


if __name__ == "__main__":
    main()
