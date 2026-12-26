"""Train and test the Perceiver head on patch features of a frozen image backbone, such as DINOv2.

train.py trains the LVSM and pose-only classifiers.
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

# Batches differ in size. Without this, the fragmented allocator can fill the GPU and slow training down.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch

from src.data.batches import DEFAULT_IMAGE_SIZE
from src.data.image_features import FeatureBatches, cache_image_features
from src.data.records import context_key, sample_key, signed_gains
from src.data.splits import load_actions, object_splits
from src.models.classifier import GainTiers, Prediction, tier_balance
from src.models.losses import BINS, GainDistributionLoss
from src.models.perceiver import MultiViewCandidatePredictor
from src.utils.devices import autocast_for, compute_precision, resolve_device
from src.utils.file_io import atomic_save
from src.utils.scoring import classification_metrics

SETS_PER_STEP = 2  # View sets that run together. Gradients accumulate up to the batch size.


def view_sets(samples, rows):
    """Rows as [view set, candidate]. The ranking loss compares the candidates of a set."""
    sets = {}
    for row in rows:
        sets.setdefault(context_key(samples[row]), []).append(row)
    if len({len(members) for members in sets.values()}) != 1:
        raise ValueError("Every view set must have the same number of candidates.")
    return torch.tensor(list(sets.values()))


def shared_intrinsics(samples, image_size):
    """The intrinsic matrix in pixels that all cameras share."""
    values = {k for s in samples for k in (*s.context_intrinsics, s.candidate_intrinsics)}
    if len(values) != 1:
        raise ValueError("The Perceiver needs the same intrinsics for all cameras.")
    fx, fy, cx, cy = (value * image_size for value in values.pop())
    return torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])


@torch.no_grad()
def predict(model, batches, rows, size):
    model.eval()
    output = torch.empty(len(batches.views), BINS)
    for chunk, inputs in batches(batches.by_views(rows), size):
        output[chunk] = model.predict_from_features(*inputs).cpu()
    return output[rows]


def score(output, samples, gains, loss_fn):
    prediction = Prediction(*(value.cpu() for value in loss_fn.decode(output)))
    error = prediction.expected_gain_db - gains
    return {**classification_metrics(samples, prediction, gains, loss_fn.tiers.levels(gains)),
            "gain_mae_db": error.abs().mean().item(),
            "gain_r2": 1 - (error.square().mean() / gains.var(unbiased=False)).item()}


def train(args):
    device = resolve_device(args.device)
    precision = compute_precision("bf16", device) if device.startswith("cuda") else "fp32"
    torch.manual_seed(args.seed)
    samples = load_actions(args.dataset, args.views_root)
    groups, assignments = object_splits(samples, args.seed, args.split_file)
    gains = signed_gains(samples)
    tiers = GainTiers.fit(gains[groups["train"]])
    sets = {name: view_sets(samples, rows) for name, rows in groups.items() if name != "test"}
    candidates = sets["train"].shape[1]
    if sets["validation"].shape[1] != candidates:
        raise ValueError("Training and validation view sets must have the same number of candidates.")
    step_size = SETS_PER_STEP * candidates
    batch_size = args.batch_size - args.batch_size % step_size
    if not 0 < batch_size <= sets["train"].numel():
        raise ValueError(f"--batch-size must be between {step_size} and the {sets['train'].numel()} training samples.")

    loss_settings = {"max_gain": args.max_gain, "sigma": args.gain_sigma, "tier_sigma": args.tier_sigma,
                     "temperature": args.temperature, "tier_weight": args.tier_weight, "rank_weight": args.rank_weight}
    loss_fn = GainDistributionLoss(tiers, **loss_settings, balance=tier_balance(tiers, gains[groups["train"]]))
    K = shared_intrinsics(samples, DEFAULT_IMAGE_SIZE)
    distance = torch.tensor([s.candidate_pose for s in samples]).reshape(-1, 4, 4)[:, :3, 3].norm(dim=1).mean().item()
    config = {"out_dim": BINS, "img_size": (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE), "scene_scale": distance,
              "backbone_name": args.backbone, "stride": args.stride, "pool_factor": args.pool_factor,
              "dim": args.dim, "depth": args.depth, "num_queries": args.num_queries, "dropout": args.dropout}
    model = MultiViewCandidatePredictor(K, **config).to(device)

    pooling = f"-p{args.pool_factor}" if args.pool_factor > 1 else ""
    folder = args.features or args.dataset.parent / f"features-{args.backbone}-s{model.backbone.stride}{pooling}"
    paths = sorted({path for sample in samples for path in sample.image_paths})
    features, image_rows = cache_image_features(model.backbone, paths, folder, DEFAULT_IMAGE_SIZE, device)
    batches = FeatureBatches(samples, features, image_rows, device, groups["train"])

    steps = args.epochs * (sets["train"].numel() // batch_size)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps, pct_start=0.05,
                                                    cycle_momentum=False)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    print(json.dumps({"settings": settings, "device": device, "features": str(folder),
                      "tier_limits_db": tiers.cutoffs.tolist(),
                      "samples": {name: len(rows) for name, rows in groups.items()}}, indent=2), flush=True)
    loss_fn.to(device)
    validation, test = sets["validation"].flatten(), torch.tensor(groups["test"])
    checkpoint = args.output / "model.pt"
    best, history = {"val_loss": float("inf")}, []
    for epoch in range(1, args.epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        shuffled = sets["train"][torch.randperm(len(sets["train"]))].flatten()
        shuffled = shuffled[:len(shuffled) // batch_size * batch_size]
        order = torch.cat([batches.by_views(batch) for batch in shuffled.split(batch_size)])
        for step, (rows, inputs) in enumerate(batches(order, step_size), 1):
            with autocast_for(precision, device):
                output = model.predict_from_features(*inputs)
            loss = loss_fn(output.float(), gains[rows].to(device), candidates) * len(rows) / batch_size
            loss.backward()
            total += loss.detach()
            if step % (batch_size // step_size) == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        output = predict(model, batches, validation, step_size).to(device)
        val_loss = loss_fn(output, gains[validation].to(device), candidates).item()
        if not math.isfinite(val_loss):
            raise ValueError("Validation loss is nonfinite.")
        report = score(output, [samples[i] for i in validation], gains[validation], loss_fn)
        history.append({"epoch": epoch, "train_loss": total.item() * batch_size / len(order), "val_loss": val_loss,
                        "validation": report})
        print(f"epoch={epoch} loss={history[-1]['train_loss']:.4f} val_loss={val_loss:.4f} "
              f"val_accuracy={report['accuracy']:.4f} val_spearman={report['within_context_spearman']:.4f} "
              f"{time.time() - start:.0f}s", flush=True)
        if val_loss < best["val_loss"]:
            best = history[-1]
            atomic_save({"config": config, "K": K, "model": model.state_dict(), "loss": loss_settings,
                         "db_cutoffs": tiers.cutoffs, "db_representatives": tiers.representatives,
                         "splits": assignments}, checkpoint)
        elif epoch - best["epoch"] >= args.patience:
            break

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model"])
    output = predict(model, batches, test, step_size)
    held_out = [samples[i] for i in test]
    atomic_save({"sample_ids": [sample_key(sample) for sample in held_out], "output": output},
                args.output / "test_output.pt")
    result = {"settings": settings, "best": best, "test": score(output.to(device), held_out, gains[test], loss_fn),
              "history": history}
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"best_epoch": best["epoch"], "validation": best["validation"], "test": result["test"]}, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Folder for model.pt, result.json, and test_output.pt.")
    parser.add_argument("--views-root", type=Path)
    parser.add_argument("--split-file", type=Path, help="Object lists. Default: a seeded 80/10/10 split.")
    parser.add_argument("--features", type=Path,
                        help="Feature cache folder. Default: beside the dataset. Built if missing.")
    parser.add_argument("--backbone", default="dinov2_vits14",
                        help="A name from FeatureExtractor in src/models/backbone.py.")
    parser.add_argument("--stride", type=int, default=32, choices=(16, 32), help="ConvNeXt and ResNet only.")
    parser.add_argument("--pool-factor", type=int, default=2, help="Average-pool the feature grid by this factor.")
    parser.add_argument("--dim", type=int, default=256, help="Width of the Perceiver.")
    parser.add_argument("--depth", type=int, default=3, help="Number of Perceiver blocks.")
    parser.add_argument("--num-queries", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4,
                        help="Stop after this many epochs without a better validation loss.")
    parser.add_argument("--batch-size", type=int, default=60,
                        help="Candidates per step, rounded down to pairs of view sets.")
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--max-gain", type=float, default=5.0, help="Upper end of the gain bins in dB.")
    parser.add_argument("--gain-sigma", type=float, default=0.12, help="Width of the HL-Gauss target in dB.")
    parser.add_argument("--tier-sigma", type=float, default=0.6, help="Width of the soft tier target in tiers.")
    parser.add_argument("--tier-weight", type=float, default=1.0, help="Weight of the tier loss, or 0 for none.")
    parser.add_argument("--rank-weight", type=float, default=1.0,
                        help="Weight of the ListNet ranking loss, or 0 for none.")
    parser.add_argument("--temperature", type=float, default=0.5, help="ListNet temperature in dB.")
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if min(args.epochs, args.patience, args.batch_size, args.pool_factor) < 1:
        parser.error("--epochs, --patience, --batch-size, and --pool-factor must be positive.")
    if min(args.gain_sigma, args.tier_sigma, args.temperature) <= 0:
        parser.error("--gain-sigma, --tier-sigma, and --temperature must be positive.")
    if (args.output / "model.pt").exists():
        parser.error("--output already contains a model.pt. Choose a new folder.")
    return train(args)


if __name__ == "__main__":
    main()
