"""Cluster step 2: train VIN-NBV on our PSNR gains and score every validation and test candidate.

AdamW, learning rate 1e-3, cosine annealing and 60 epochs are the paper's. A batch holds all candidates of a few
objects. The checkpoint with the lowest validation CORAL loss is kept; test is scored once, after training.
With the PSNR gain, labels follow src/data/gain_rules.py: six classes, the lowest for the redundant views; candidates
below 0 dB are not in the inputs, and only reconstructed candidates are scored; one seed. The RRI target (--rri-labels)
keeps the paper's 15 classes, every candidate and three seeds.
In training the candidate cameras are jittered by up to half a lattice radius. With --variants the clouds are also those of
jittered context cameras: every step draws one camera variant per context.
Resumable per epoch. Output: <output>/seed<S>.pt and <output>/scores.pt
"""
import argparse
import fcntl
import json
from pathlib import Path
import time

import torch

from baselines.data import SEEDS, SPLITS, save_scores
from baselines.vin_nbv.model import RankLabels, VIN, Clouds, coral_loss, expected_class, view_features
from src.data.fibonacci_jitter import FibonacciJitter
from src.data.gain_rules import CLASSES, RULES, classes
from src.utils.file_io import atomic_save


def use_rri(data, path):
    """Replace the PSNR gains by VIN-NBV's own target, the RRI from plain point-to-point Chamfer distances.

    Unlike the PSNR gain, an RRI of zero is an ordinary (lowest) label. Only objects without a valid label are left out.
    """
    labels = torch.load(path, weights_only=True)
    if labels["identity"] != data["identity"]:
        raise ValueError(f"{path} was made for other actions.")
    base, new = labels["chamfer_sampled"].T
    data["gains"], data["trainable"] = ((base - new) / base).float(), labels["usable"]
    if not data["gains"][data["trainable"]].isfinite().all():
        raise ValueError("A usable action has no finite RRI.")
    for name, rows in data["indices"].items():
        share = float(data["trainable"][rows].float().mean())
        print(f"RRI labels: {share:.1%} of the {name} actions", flush=True)
        if share < .9:
            raise ValueError(f"Too few {name} actions have an RRI label. Run baselines/rri/rri.sbatch for all sweeps first.")


def load_clouds(folder, contexts, device):
    """The clouds in order. A few objects may have none (no 3-D model); they become empty."""
    shards, absent = [], 0
    for c in contexts:
        path = folder / "shards" / f"{c}.pt"
        absent += not path.is_file()
        shards.append(torch.load(path, weights_only=True) if path.is_file() else
                      dict(points=torch.zeros(0, 3, dtype=torch.short), normals=torch.zeros(0, 3, dtype=torch.int8),
                           count=torch.zeros(0, dtype=torch.uint8), radius=1.))
    print(f"{absent} of {len(contexts)} contexts have no cloud", flush=True)
    if absent > .05 * len(contexts):
        raise ValueError(f"Too many clouds are missing in {folder}.")
    return Clouds(shards, device)


class VariantClouds:
    """The clouds of every camera variant (src/features/jittered.py), kept in main memory. A batch moves only its own ones."""

    def __init__(self, folder, contexts, device):
        self.shards = [torch.load(folder / f"{c}.pt", weights_only=True) for c in contexts]
        self.device = device
        self.variants = max(map(len, self.shards))

    def pick(self, contexts, variants):
        """The clouds of these contexts in their variants. Contexts without variants have only the true cameras."""
        return Clouds([self.shards[c][v] for c, v in zip(contexts.tolist(), variants.tolist())], self.device)


def object_batches(data, rows, size, generator):
    """All rows of `size` random objects per batch."""
    owner = data["object_of"][rows]
    objects = owner.unique()
    for part in objects[torch.randperm(len(objects), generator=generator)].split(size):
        yield rows[torch.isin(owner, part)]


def inputs(data, clouds, rows, device, rotation=None, variants=None):
    """variants: one camera variant per context, for clouds and candidate cameras that were jittered beforehand."""
    context = data["context_of"][rows]
    if isinstance(clouds, VariantClouds):
        variants = torch.zeros(len(data["contexts"]), dtype=torch.long) if variants is None else variants
        poses = data["variant_poses"][rows, variants[context]]
        own, context = context.unique(return_inverse=True)
        clouds = clouds.pick(own, variants[own])
    else:
        poses = data["poses"][rows]
    if rotation is not None:
        turn = torch.eye(4).repeat(len(rotation), 1, 1)
        turn[:, :3, :3] = rotation
        poses = turn[data["camera_ids"][rows]] @ poses
    grid, empty = view_features(clouds, context.to(device), poses.to(device),
                                data["intrinsics"][rows].to(device))
    return grid, empty, data["views"][rows].to(device)


@torch.no_grad()
def predict(model, data, clouds, rows, device, batch=128):
    model.eval()
    return torch.cat([model(*inputs(data, clouds, part, device)).float().cpu() for part in rows.split(batch)])


def mean_spearman(data, rows, scores):
    """Within-context Spearman averaged over contexts, for the log only."""
    out = []
    for c in data["context_of"][rows].unique():
        at = data["context_of"][rows] == c
        ranks = torch.stack([v[at].argsort().argsort().double() for v in (scores, data["gains"][rows])])
        if at.sum() > 1:
            out.append(torch.corrcoef(ranks)[0, 1])
    return float(torch.stack(out).mean())


def fit(data, clouds, labels, seed, args, config):
    path, state_path = args.output / f"seed{seed}.pt", args.output / f"seed{seed}.last.pt"
    if path.is_file():
        saved = torch.load(path, weights_only=True)
        if saved["config"] != config:
            raise ValueError(f"{path} was trained with another configuration.")
        return saved
    trainable = data["trainable"]
    fitted = data.get("fitted", data["indices"])
    training, validation = (fitted[k][trainable[fitted[k]]] for k in ("train", "validation"))
    torch.manual_seed(seed)
    model = VIN(**({} if args.rri_labels else dict(classes=CLASSES))).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    steps = -(-len(data["object_of"][training].unique()) // args.objects)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps * args.epochs)
    jitter = (FibonacciJitter(data["directions"], 90., .5 * args.pose_jitter)
              if args.pose_jitter and not args.variants else None)
    best, log, first = None, [], 1
    if state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError(f"{state_path} was trained with another configuration.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        best, log, first = state["best"], state["log"], state["epoch"] + 1
    for epoch in range(first, args.epochs + 1):
        started, total = time.monotonic(), 0.
        model.train()
        order = torch.Generator().manual_seed(seed * 1000003 + epoch)
        for step, rows in enumerate(object_batches(data, training, args.objects, order)):
            rotation = jitter.rotations(seed, epoch * 1000 + step)[0] if jitter else None
            variants = (torch.randint(clouds.variants, (len(data["contexts"]),), generator=order)
                        if isinstance(clouds, VariantClouds) else None)
            loss = coral_loss(model(*inputs(data, clouds, rows, args.device, rotation, variants)), labels[rows].to(args.device))
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss in epoch {epoch}.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += float(loss.detach()) * len(rows)
        logits = predict(model, data, clouds, validation, args.device)
        row = dict(epoch=epoch, train_loss=total / len(training), validation_loss=float(coral_loss(logits, labels[validation])),
                   validation_spearman=mean_spearman(data, validation, expected_class(logits)),
                   seconds=time.monotonic() - started)
        log.append(row)
        if best is None or row["validation_loss"] < best["loss"]:
            best = dict(loss=row["validation_loss"], epoch=epoch,
                        model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        atomic_save(dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         schedule=schedule.state_dict(), best=best, log=log, epoch=epoch), state_path)
        print(f"seed {seed} epoch {epoch:2d}  train {row['train_loss']:.3f}  val {row['validation_loss']:.3f}  "
              f"val Spearman {row['validation_spearman']:.3f}  {row['seconds']:.0f}s", flush=True)
    model.load_state_dict(best["model"])
    result = dict(config=config, model=best["model"], epoch=best["epoch"], log=log,
                  scores={k: expected_class(predict(model, data, clouds, data["indices"][k], args.device))
                          for k in ("validation", "test")})
    if "fitted" in data:  # classes of the redundant views too, for baselines/classes.py
        result["classes"] = {k: (predict(model, data, clouds, fitted[k], args.device) > 0).sum(1) for k in SPLITS}
    atomic_save(result, path)
    state_path.unlink()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--clouds", type=Path, help="Output directory of depth.py")
    source.add_argument("--variants", type=Path, help="Output directory of src.features.jittered; needs the vin-inputs.pt of "
                                                     "experiments/gain_rules/train_jittered.py and replaces --pose-jitter")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--objects", type=int, default=4, help="Objects per batch, about 30 candidates each")
    parser.add_argument("--pose-jitter", type=float, default=.5, help="Cap in lattice radii, 0 = off")
    parser.add_argument("--rri-labels", type=Path, help="Train on the RRI of this rri-labels.pt instead of the PSNR gain")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = torch.load(args.inputs, weights_only=True)
    config = dict(identity=data["identity"], clouds=json.loads(((args.clouds or args.variants) / "spec.json").read_text()),
                  epochs=args.epochs, objects=args.objects, pose_jitter="variants" if args.variants else args.pose_jitter)
    seeds = (77, 78, 79) if args.rri_labels else SEEDS
    if args.rri_labels and "rules" in data or not args.rri_labels and data.get("rules") != RULES:
        raise ValueError(f"{args.inputs} is for the other target or older rules. See baselines/vin_nbv/inputs.py.")
    data["trainable"] = torch.ones(len(data["gains"]), dtype=torch.bool)
    if not args.rri_labels:
        config["rules"] = RULES
    else:
        use_rri(data, args.rri_labels)
        config["target"] = "rri"  # absent for the PSNR gain, so that earlier runs can still resume
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.monotonic()
        if args.variants:
            clouds = VariantClouds(args.variants / "clouds", data["contexts"], args.device)
        else:
            clouds = load_clouds(args.clouds, data["contexts"], args.device)
        print(f"Clouds of {len(data['contexts'])} contexts loaded in {time.monotonic() - started:.0f}s", flush=True)
        training = data["indices"]["train"]
        labels = (RankLabels(data["gains"], data["views"], training[data["trainable"][training]]).classes if args.rri_labels
                  else classes(data["gains"]))
        fits = {seed: fit(data, clouds, labels, seed, args, config) for seed in seeds}
        save_scores(args.output / "scores.pt",
                    {k: ([data["keys"][i] for i in data["indices"][k].tolist()],
                         torch.stack([f["scores"][k] for f in fits.values()])) for k in ("validation", "test")},
                    rules=None if args.rri_labels else RULES)
        if not args.rri_labels:
            atomic_save(dict(rules=RULES, **{k: dict(keys=[data["keys"][i] for i in data["fitted"][k].tolist()],
                                                     classes=torch.stack([f["classes"][k] for f in fits.values()]))
                                             for k in SPLITS}), args.output / "classes.pt")
        print(f"Done: {args.output / 'scores.pt'}, best epochs {[f['epoch'] for f in fits.values()]}", flush=True)


if __name__ == "__main__":
    main()
