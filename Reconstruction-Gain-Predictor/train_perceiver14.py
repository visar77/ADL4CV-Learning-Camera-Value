"""Train Perceiver14, Perceiver14V2 or TwoShapeNet, which predict the PSNR gain of a candidate on each of the 14 test views.

All read frozen DINOv2 features of the context images. Perceiver14 adds a visual hull, Perceiver14V2 depth maps of VGGT-1B,
and TwoShapeNet depth maps of Depth Anything 3 and numbers on the unknown part of the shape. Features, image maps, depth maps
and shape numbers are computed once and cached beside the dataset.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import time

# Batches differ in size. Without this, the fragmented allocator can fill the GPU and slow training down.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch

from src.data.batches import DEFAULT_IMAGE_SIZE
from src.data.depth_maps import DepthMaps, cache_depth_maps
from src.data.image_features import cache_image_features, cache_image_maps
from src.data.perceiver14 import Perceiver14Data, view_gains
from src.data.perceiver14v2 import Perceiver14V2Data
from src.data.records import sample_key
from src.data.splits import load_actions, object_splits, view_sets
from src.data.two_shape_net import TwoShapeData
from src.models.backbone import FeatureExtractor
from src.models.classifier import FIXED_CUTOFFS
from src.models.da3 import DA3Depth
from src.models.da3 import SIDE as DA3_SIDE
from src.models.perceiver14 import Perceiver14, fit_calibration, gain_tiers, tier_log_probs
from src.models.perceiver14v2 import Perceiver14V2
from src.models.two_shape_net import TwoShapeNet
from src.models.vggt import SIDE, VGGTDepth
from src.utils.devices import autocast_for, compute_precision, resolve_device
from src.utils.file_io import atomic_save
from src.utils.scoring import view_set_metrics

BACKBONE, POOL = "dinov2_vits14", 2
SETTINGS = {  # The best settings of each model. The best epoch has the lowest log loss of the tiers on validation, for
    # Perceiver14V2 and TwoShapeNet after the calibration is fitted there, which forgives a network that only got too sure of
    # itself.
    "perceiver14": {"network": Perceiver14, "blocks": None, "epochs": 16, "lr": 1.5e-4, "ema": 0.99, "ema_start": 0.6,
                    "select": "log_loss"},
    "perceiver14v2": {"network": Perceiver14V2, "blocks": (2, 12), "epochs": 14, "lr": 5e-4, "ema": 0.995,
                      "ema_start": 0.2, "select": "calibrated_log_loss"},
}
SETTINGS["twoshapenet"] = SETTINGS["perceiver14v2"] | {"network": TwoShapeNet}
CALIBRATION_LR = 0.01  # theta starts at 0 and would hardly move with the learning rate of the network.


def make_backbone(blocks):
    layers = None if blocks is None else tuple(block - 1 for block in blocks)
    return FeatureExtractor(BACKBONE, pool_factor=POOL, multi_layers=layers)


def load_data(name, samples, groups, gains, folder, device):
    """Reads the caches in this folder, and builds those that are missing."""
    blocks = SETTINGS[name]["blocks"]
    paths = sorted({path for sample in samples for path in sample.image_paths})
    backbone = make_backbone(blocks).to(device)
    suffix = "" if blocks is None else "-blocks" + "+".join(map(str, blocks))
    features = cache_image_features(backbone, paths, folder / f"features-{BACKBONE}-s{backbone.stride}-p{POOL}{suffix}",
                                    DEFAULT_IMAGE_SIZE, device)
    del backbone
    maps = cache_image_maps(paths, folder / "image-maps", device)
    if name == "perceiver14":
        return Perceiver14Data(samples, groups, gains, features, maps, device)
    sets = torch.cat([view_sets(samples, rows) for rows in groups.values()])
    if name == "twoshapenet":
        cache_depth_maps(samples, sets, folder / "da3-views", lambda: DA3Depth(device), DA3_SIDE, device)
        return TwoShapeData(samples, groups, gains, features, maps, device, DepthMaps(folder / "da3-views", samples),
                            folder=folder / "shape-numbers")
    cache_depth_maps(samples, sets, folder / "vggt-views", lambda: VGGTDepth(device), SIDE, device)
    return Perceiver14V2Data(samples, groups, gains, features, maps, device, DepthMaps(folder / "vggt-views", samples))


@torch.no_grad()
def predict(model, data, rows, precision, size=12):
    """model.decode() for every candidate, each [view set,candidate,14]."""
    model.eval()
    parts = []
    for chunk in rows.split(size):
        with autocast_for(precision, data.device):
            logits = model(data.batch(chunk))
        parts.append({name: values.unflatten(0, chunk.shape).cpu() for name, values in model.decode(logits).items()})
    return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}


def score(decoded, theta, truth):
    return view_set_metrics(decoded["gains"].mean(dim=-1), tier_log_probs(**decoded, theta=theta), truth, gain_tiers(truth))


@torch.no_grad()
def update_average(average, model, decay):
    torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 1 - decay)


def train(args):
    device = resolve_device(args.device)
    precision = compute_precision("bf16", device) if device.startswith("cuda") else "fp32"
    samples = load_actions(args.dataset, args.views_root)
    groups, assignments = object_splits(samples, args.seed, args.split_file)
    data = load_data(args.model, samples, groups, view_gains(samples, args.dataset), args.cache or args.dataset.parent, device)
    training, validation = data.rows["train"], data.rows["validation"]
    steps = len(training) // args.sets
    if not steps:
        raise ValueError(f"--sets must be at most the {len(training)} training view sets.")

    torch.manual_seed(args.seed)
    defaults = SETTINGS[args.model]
    config = {"feature_dim": data.feature_dim, **{name: getattr(args, name) for name in ("dim", "depth", "dropout")
                                                  if getattr(args, name) is not None}}
    model = defaults["network"](**config).to(device)
    if hasattr(model, "fit_quantiles"):
        model.fit_quantiles(data.batch(rows) for rows in training[::6].split(20))
    average = copy.deepcopy(model)
    total_steps = args.epochs * steps
    average_from = int(total_steps * defaults["ema_start"])
    weights = [p for name, p in model.named_parameters() if name != "theta"]
    optimizer = torch.optim.AdamW([{"params": weights}, {"params": [model.theta], "weight_decay": 0.0}],
                                  lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, [args.lr, CALIBRATION_LR], total_steps=total_steps,
                                                    pct_start=0.05, cycle_momentum=False)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    print(json.dumps({"settings": settings, "config": config, "device": device,
                      "view_sets": {name: len(rows) for name, rows in data.rows.items()}}, indent=2), flush=True)

    truth, checkpoint = data.gains[validation].mean(dim=-1).cpu(), args.output / "model.pt"
    best, history, done = None, [], 0
    for epoch in range(1, args.epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        for rows in training[torch.randperm(len(training))[:steps * args.sets]].split(args.sets):
            with autocast_for(precision, device):
                logits = model(data.batch(rows))
            loss = model.loss(logits, data.targets(rows), rows.shape[1])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            total, done = total + loss.detach(), done + 1
            updates = done - average_from
            update_average(average, model, min(defaults["ema"], updates / (updates + 10)) if updates > 0 else 0.0)

        decoded = predict(average, data, validation, precision)
        calibration = fit_calibration(truth, decoded)
        report = {"epoch": epoch, "train_loss": total.item() / steps, **score(decoded, average.theta.detach().cpu(), truth)}
        report["calibrated_log_loss"] = score(decoded, calibration, truth)["log_loss"]
        history.append(report)
        print(" ".join(f"{key}={value:.4f}" for key, value in report.items() if key != "epoch")
              + f" epoch={epoch} {time.time() - start:.0f}s", flush=True)
        if not math.isfinite(report["log_loss"]):
            raise ValueError("Validation loss is nonfinite.")
        if best is None or report[defaults["select"]] < best[defaults["select"]]:
            best = report
            atomic_save({"model_name": args.model, "config": config, "model": average.state_dict(), "calibration": calibration,
                         "db_cutoffs": list(FIXED_CUTOFFS), "scene": data.scene(), "splits": assignments}, checkpoint)
            atomic_save({"rows": validation, **decoded}, args.output / "validation_output.pt")
        elif epoch - best["epoch"] >= args.patience:
            break

    result = {"settings": settings, "config": config, "best": best, "history": history}
    if args.test:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        rows = data.rows["test"]
        decoded = predict(model, data, rows, precision)
        result["test"] = score(decoded, saved["calibration"].cpu(), data.gains[rows].mean(dim=-1).cpu())
        atomic_save({"sample_ids": [sample_key(samples[i]) for i in rows.flatten()], "rows": rows, **decoded},
                    args.output / "test_output.pt")
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"best": best, "test": result.get("test")}, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=tuple(SETTINGS))
    parser.add_argument("--dataset", required=True, type=Path,
                        help="Manifest with the scores on all 14 test views (dataset.py --metrics-key metrics_14view).")
    parser.add_argument("--output", required=True, type=Path, help="Folder for model.pt, result.json, and the predictions.")
    parser.add_argument("--views-root", type=Path)
    parser.add_argument("--split-file", type=Path, help="Object lists. Default: a seeded 80/10/10 split.")
    parser.add_argument("--cache", type=Path, help="Folder of the caches. Default: beside the dataset. Built if missing.")
    parser.add_argument("--test", action="store_true", help="Score the best epoch on the test split.")
    parser.add_argument("--dim", type=int, help="Width. Default: 256 for perceiver14, 128 for the others.")
    parser.add_argument("--depth", type=int, help="Perceiver blocks. Default: 3 for perceiver14, 2 for the others.")
    parser.add_argument("--dropout", type=float, help="Default: 0.15 for perceiver14, 0.2 for the others.")
    parser.add_argument("--epochs", type=int, help="Default: 16 for perceiver14, 14 for the others.")
    parser.add_argument("--lr", type=float, help="Default: 1.5e-4 for perceiver14, 5e-4 for the others.")
    parser.add_argument("--patience", type=int, default=5, help="Stop after this many epochs without a better log loss.")
    parser.add_argument("--sets", type=int, default=6, help="View sets per step, with all their candidates.")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    for name in ("epochs", "lr"):
        if getattr(args, name) is None:
            setattr(args, name, SETTINGS[args.model][name])
    if min(args.epochs, args.patience, args.sets) < 1:
        parser.error("--epochs, --patience, and --sets must be positive.")
    if (args.output / "model.pt").exists():
        parser.error("--output already contains a model.pt. Choose a new folder.")
    return train(args)


if __name__ == "__main__":
    main()
