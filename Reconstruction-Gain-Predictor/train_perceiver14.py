"""Train Perceiver14, Perceiver14V2, TwoShapeNet or BeliefNet, which predict the PSNR gain of a candidate on each of
the 14 test views.

All read frozen DINOv2 features of the context images. Perceiver14 adds a visual hull, Perceiver14V2 depth maps of VGGT-1B,
and TwoShapeNet depth maps of Depth Anything 3 and numbers on the unknown part of the shape.
BeliefNet computes in closed form what one more camera adds to the beliefs
about the points of a completed shape. Everything that the models read is computed once and cached beside the dataset.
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
from src.data.belief_net import BeliefData, cache_points
from src.data.completed_shapes import CompletedShapes, ContextViews, cache_completed_shapes, cache_small_images
from src.data.depth_maps import DepthMaps, cache_depth_maps
from src.data.image_features import cache_image_features, cache_image_maps
from src.data.object_scale import cache_object_scale
from src.data.perceiver14 import Perceiver14Data, view_scores
from src.data.perceiver14v2 import Perceiver14V2Data
from src.data.records import sample_key
from src.data.splits import load_actions, object_splits, view_sets
from src.data.two_shape_net import TwoShapeData
from src.models.backbone import FeatureExtractor
from src.models.belief_net import BeliefNet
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
                    "select": "log_loss", "sets": 6, "weight_decay": 0.05, "warmup": 0.05, "precision": "bf16"},
    "perceiver14v2": {"network": Perceiver14V2, "blocks": (2, 12), "epochs": 14, "lr": 5e-4, "ema": 0.995,
                      "ema_start": 0.2, "select": "calibrated_log_loss", "sets": 6, "weight_decay": 0.05, "warmup": 0.05,
                      "precision": "bf16"},
}
SETTINGS["twoshapenet"] = SETTINGS["perceiver14v2"] | {"network": TwoShapeNet}
SETTINGS["beliefnet"] = SETTINGS["twoshapenet"] | {"network": BeliefNet, "epochs": 20, "lr": 1e-3, "ema": 0.99, "sets": 12,
                                                  "weight_decay": 0.1, "warmup": 0.1, "precision": "fp32"}
SIZES = "dim", "depth", "context_layers", "dropout", "token_dropout", "channel_dropout"  # Options of the networks
CALIBRATION_LR = 0.01  # theta starts at 0 and would hardly move with the learning rate of the network.


def make_backbone(blocks):
    layers = None if blocks is None else tuple(block - 1 for block in blocks)
    return FeatureExtractor(BACKBONE, pool_factor=POOL, multi_layers=layers)


def load_belief_data(samples, groups, scores, paths, folder, features, device):
    """The inputs of BeliefNet. paths: of all images. features: folder of the image features, and the result of
    cache_image_features()."""
    small = cache_small_images(paths, folder / "small-images-128", device)
    views = ContextViews(samples, groups, small, DepthMaps(folder / "da3-views", samples), device)
    cache_completed_shapes(views, folder / "completed-shapes")
    scale = cache_object_scale(views, CompletedShapes(folder / "completed-shapes"), folder / "object-scale")
    sources = {"images": folder / "small-images-128", "shapes": folder / "completed-shapes", "depth": folder / "da3-views"}
    points = cache_points(views, folder / "belief-points", sources, features)
    if views.device.type == "cuda":
        torch.cuda.empty_cache()
    return BeliefData(views, scores, points=points, scale=scale, numbers=folder / "shape-numbers-redundant")


def load_data(name, samples, groups, scores, folder, device):
    """Reads the caches in this folder, and builds those that are missing. scores: view_scores()."""
    psnr = scores[..., 0]
    gains = psnr.diff(dim=2)[..., 0].float()
    blocks = SETTINGS[name]["blocks"]
    paths = sorted({path for sample in samples for path in sample.image_paths})
    backbone = make_backbone(blocks).to(device)
    suffix = "" if blocks is None else "-blocks" + "+".join(map(str, blocks))
    feature_folder = folder / f"features-{BACKBONE}-s{backbone.stride}-p{POOL}{suffix}"
    features = cache_image_features(backbone, paths, feature_folder, DEFAULT_IMAGE_SIZE, device)
    del backbone
    sets = torch.cat([view_sets(samples, rows) for rows in groups.values()])
    if name not in ("perceiver14", "perceiver14v2"):
        cache_depth_maps(samples, sets, folder / "da3-views", lambda: DA3Depth(device), DA3_SIDE, device)
    if name == "beliefnet":
        return load_belief_data(samples, groups, scores, paths, folder, (feature_folder, *features), device)
    maps = cache_image_maps(paths, folder / "image-maps", device)
    if name == "perceiver14":
        return Perceiver14Data(samples, groups, gains, features, maps, device)
    if name == "twoshapenet":
        return TwoShapeData(samples, groups, gains, features, maps, device, DepthMaps(folder / "da3-views", samples),
                            folder=folder / "shape-numbers-redundant")
    cache_depth_maps(samples, sets, folder / "vggt-views", lambda: VGGTDepth(device), SIDE, device)
    return Perceiver14V2Data(samples, groups, gains, features, maps, device, DepthMaps(folder / "vggt-views", samples))


def split_layouts(samples, rows, held_out):
    """The view sets [view set,candidate] whose camera layout isn't held out, and those whose layout is. The layout is the part
    of the experiment ID before _seed_, such as random_5."""
    layouts = [samples[row].experiment_id.split("_seed_")[0] for row in rows[:, 0].tolist()]
    unknown = set(held_out) - set(layouts)
    if unknown:
        raise ValueError(f"No view set has the layout {', '.join(sorted(unknown))}. "
                         f"There are {', '.join(sorted(set(layouts)))}.")
    new = torch.tensor([layout in held_out for layout in layouts])
    if new.all():
        raise ValueError("--hold-out leaves no view sets for the training.")
    return rows[~new], rows[new]


def parameter_groups(model, lr, weight_decay):
    """Groups for AdamW, and the learning rate of each."""
    own = getattr(model, "own_rate", ("theta",))
    groups = {"network": [], "own": []}
    for name, weights in model.named_parameters():
        groups["own" if name in own else "network"].append(weights)
    return ([{"params": groups["network"], "weight_decay": weight_decay}, {"params": groups["own"], "weight_decay": 0.0}],
            [lr, CALIBRATION_LR])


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


def without_redundant(samples, rows, decoded, truth):
    """The outputs and gains of the candidates that show something new. Redundant ones are easy, since the camera poses give
    them away, and raise the accuracy."""
    new = torch.tensor([samples[row].label_kind != "redundancy_control" for row in rows.flatten()]).view(rows.shape)
    return {name: values[new].view(len(rows), -1, values.shape[-1]) for name, values in decoded.items()}, \
        truth[new].view(len(rows), -1)


@torch.no_grad()
def update_average(average, model, decay):
    torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 1 - decay)


def train(args):
    device = resolve_device(args.device)
    defaults = SETTINGS[args.model]
    precision = compute_precision(defaults["precision"], device) if device.startswith("cuda") else "fp32"
    samples = load_actions(args.dataset, args.views_root, redundant=True)
    groups, assignments = object_splits(samples, args.seed, args.split_file)
    data = load_data(args.model, samples, groups, view_scores(samples, args.dataset), args.cache or args.dataset.parent, device)
    training, _ = split_layouts(samples, data.rows["train"], args.hold_out)
    validation, new_layouts = split_layouts(samples, data.rows["validation"], args.hold_out)
    steps = len(training) // args.sets
    if not steps:
        raise ValueError(f"--sets must be at most the {len(training)} training view sets.")

    torch.manual_seed(args.seed)
    config = {name: getattr(args, name) for name in SIZES if getattr(args, name) is not None}
    if data.feature_dim is not None:
        config["feature_dim"] = data.feature_dim
    model = defaults["network"](**config).to(device)
    if hasattr(model, "fit_quantiles"):
        model.fit_quantiles(data.batch(rows) for rows in training[::6].split(20))
    if hasattr(model, "fit_targets"):
        model.fit_targets(data.errors(training))
    average = copy.deepcopy(model)
    total_steps = args.epochs * steps
    average_from = int(total_steps * defaults["ema_start"])
    weights, rates = parameter_groups(model, args.lr, args.weight_decay)
    optimizer = torch.optim.AdamW(weights, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, rates, total_steps=total_steps,
                                                    pct_start=defaults["warmup"], cycle_momentum=False)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    print(json.dumps({"settings": settings, "config": config, "device": device,
                      "view_sets": {"train": len(training), "validation": len(validation), "new_layouts": len(new_layouts),
                                    "test": len(data.rows["test"])}}, indent=2), flush=True)

    truth, checkpoint = data.gains[validation].mean(dim=-1).cpu(), args.output / "model.pt"
    versions = getattr(data, "versions", 1)  # Of every view set of the training
    best, history, done = None, [], 0
    for epoch in range(1, args.epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        for rows in training[torch.randperm(len(training))[:steps * args.sets]].split(args.sets):
            batch = data.batch(rows, torch.randint(versions, ()).item()) if versions > 1 else data.batch(rows)
            with autocast_for(precision, device):
                logits = model(batch)
            loss = model.loss(logits, data.targets(rows), rows.shape[1], args.rank_weight)
            if hasattr(model, "error_loss"):
                loss = loss + model.error_loss(data.errors(rows))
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
    final = {"new_layouts": new_layouts} if args.hold_out else {}  # Neither set plays a part in the choice of the epoch.
    if args.test:
        final["test"] = data.rows["test"]
    if final:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
    for name, rows in final.items():
        decoded = predict(model, data, rows, precision)
        gains = data.gains[rows].mean(dim=-1).cpu()
        result[name] = score(decoded, saved["calibration"].cpu(), gains)
        new_decoded, new_gains = without_redundant(samples, rows, decoded, gains)
        result[f"{name}_without_redundant"] = score(new_decoded, saved["calibration"].cpu(), new_gains)
        atomic_save({"sample_ids": [sample_key(samples[i]) for i in rows.flatten()], "rows": rows, **decoded},
                    args.output / f"{name}_output.pt")
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    scores = {key: result[key] for name in final for key in (name, f"{name}_without_redundant")}
    print(json.dumps({"best": best, **scores}, indent=2))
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
    parser.add_argument("--depth", type=int,
                        help="Perceiver blocks, for beliefnet blocks over the test views. Default: 3 for perceiver14, 2 for the "
                             "others.")
    parser.add_argument("--context-layers", type=int,
                        help="Self-attention blocks between the context images. Default: 2 for perceiver14, 1 for the others. "
                             "Not for beliefnet.")
    parser.add_argument("--dropout", type=float, help="Default: 0.15 for perceiver14 and beliefnet, 0.2 for the others.")
    parser.add_argument("--token-dropout", type=float,
                        help="Share of the patch tokens removed in training. Default: 0.15 for perceiver14, 0.3 for the others. "
                             "Not for beliefnet.")
    parser.add_argument("--channel-dropout", type=float,
                        help="Share of the DINOv2 channels removed in training. Default: 0.2. Not for perceiver14 and "
                             "beliefnet.")
    parser.add_argument("--hold-out", nargs="+", default=[], metavar="LAYOUT",
                        help="Camera layouts such as random_5 that the training doesn't see. The best epoch and the calibration "
                             "come from the other layouts of validation, then these are scored as new_layouts.")
    parser.add_argument("--epochs", type=int, help="Default: 16 for perceiver14, 20 for beliefnet, 14 for the others.")
    parser.add_argument("--lr", type=float, help="Default: 1.5e-4 for perceiver14, 1e-3 for beliefnet, 5e-4 for the others.")
    parser.add_argument("--patience", type=int, default=5, help="Stop after this many epochs without a better log loss.")
    parser.add_argument("--sets", type=int,
                        help="View sets per step, with all their candidates. Default: 12 for beliefnet, 6 for the others.")
    parser.add_argument("--weight-decay", type=float, help="Default: 0.1 for beliefnet, 0.05 for the others.")
    parser.add_argument("--rank-weight", type=float, default=1.0, help="Weight of the ranking loss (ListNet).")
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    for name in ("epochs", "lr", "sets", "weight_decay"):
        if getattr(args, name) is None:
            setattr(args, name, SETTINGS[args.model][name])
    if min(args.epochs, args.patience, args.sets) < 1:
        parser.error("--epochs, --patience, and --sets must be positive.")
    if not 0 <= args.rank_weight < math.inf:
        parser.error("--rank-weight must be zero or a positive number.")
    unknown = {"perceiver14": ("channel_dropout",), "beliefnet": ("context_layers", "token_dropout", "channel_dropout")}
    for name in unknown.get(args.model, ()):
        if getattr(args, name) is not None:
            parser.error(f"{args.model} has no --{name.replace('_', '-')}.")
    if (args.output / "model.pt").exists():
        parser.error("--output already contains a model.pt. Choose a new folder.")
    return train(args)


if __name__ == "__main__":
    main()
