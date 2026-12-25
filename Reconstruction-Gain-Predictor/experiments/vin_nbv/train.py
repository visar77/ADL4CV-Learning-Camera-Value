"""Cluster step 2: train VIN-NBV on our PSNR gains and score every validation and test candidate.

AdamW, learning rate 1e-3, cosine annealing and 60 epochs are the paper's. A batch holds all candidates of a few
objects. The checkpoint with the lowest validation CORAL loss is kept; test is scored once, after training.
Candidates without a gain (<= 0 dB) are left out of the fit and of the validation loss, but are ranked, as for
hl_reg_wide. The candidate cameras are jittered in training like in every other model (pose_jitter.py).
Resumable per epoch. Output: <output>/seed<S>.pt and <output>/vin-scores.pt
"""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import torch

from model import RankLabels, VIN, Clouds, coral_loss, expected_class, view_features
from src.data.fibonacci_jitter import FibonacciJitter
from src.utils.file_io import atomic_save

SEEDS = (77, 78, 79)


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
            raise ValueError(f"Too few {name} actions have an RRI label. Run rri_oracle for all sweeps first.")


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


def object_batches(data, rows, size, generator):
    """All rows of `size` random objects per batch."""
    owner = data["object_of"][rows]
    objects = owner.unique()
    for part in objects[torch.randperm(len(objects), generator=generator)].split(size):
        yield rows[torch.isin(owner, part)]


def inputs(data, clouds, rows, device, rotation=None):
    poses = data["poses"][rows]
    if rotation is not None:
        turn = torch.eye(4).repeat(len(rotation), 1, 1)
        turn[:, :3, :3] = rotation
        poses = turn[data["camera_ids"][rows]] @ poses
    grid, empty = view_features(clouds, data["context_of"][rows].to(device), poses.to(device),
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
    training, validation = (data["indices"][k][trainable[data["indices"][k]]] for k in ("train", "validation"))
    torch.manual_seed(seed)
    model = VIN().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    steps = -(-len(data["object_of"][training].unique()) // args.objects)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps * args.epochs)
    jitter = FibonacciJitter(data["directions"], 90., .5 * args.pose_jitter) if args.pose_jitter else None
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
            loss = coral_loss(model(*inputs(data, clouds, rows, args.device, rotation)), labels[rows].to(args.device))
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
    atomic_save(result, path)
    state_path.unlink()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--clouds", type=Path, required=True, help="Output directory of depth.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--objects", type=int, default=4, help="Objects per batch, about 30 candidates each")
    parser.add_argument("--pose-jitter", type=float, default=.5, help="Cap in lattice radii, 0 = off")
    parser.add_argument("--rri-labels", type=Path, help="Train on the RRI of this rri-labels.pt instead of the PSNR gain")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = torch.load(args.inputs, weights_only=True)
    config = dict(identity=data["identity"], clouds=json.loads((args.clouds / "spec.json").read_text()),
                  epochs=args.epochs, objects=args.objects, pose_jitter=args.pose_jitter)
    data["trainable"] = data["gains"] > 0
    if args.rri_labels:
        use_rri(data, args.rri_labels)
        config["target"] = "rri"  # absent for the PSNR gain, so that earlier runs can still resume
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.monotonic()
        clouds = load_clouds(args.clouds, data["contexts"], args.device)
        print(f"{len(data['contexts'])} clouds, {len(clouds.points) / 1e6:.0f} M points, "
              f"{time.monotonic() - started:.0f}s", flush=True)
        training = data["indices"]["train"]
        labels = RankLabels(data["gains"], data["views"], training[data["trainable"][training]]).classes
        fits = {seed: fit(data, clouds, labels, seed, args, config) for seed in SEEDS}
        atomic_save(dict(config=config, identity=data["identity"], indices={k: data["indices"][k] for k in ("validation", "test")},
                         epochs={str(s): f["epoch"] for s, f in fits.items()},
                         scores={k: torch.stack([f["scores"][k] for f in fits.values()]) for k in ("validation", "test")}),
                    args.output / "vin-scores.pt")
        print(f"Done: {args.output / 'vin-scores.pt'}", flush=True)


if __name__ == "__main__":
    main()
