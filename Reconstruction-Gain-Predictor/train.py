"""Train a gain classifier on frozen image features or camera poses."""
import argparse
import json
import math
from functools import partial
from pathlib import Path
from tempfile import mkdtemp

import torch
from torch.utils.tensorboard import SummaryWriter

from dinov2_features import DINOv2FeatureStore, DINOv2PatchFeatureStore
from lvsm_features import FeatureStore
from src.data.records import sample_key, signed_gains
from src.data.splits import load_actions, object_splits, observation_signatures
from src.models.classifier import CLASSES, GainTiers, classification_loss, create_classifier
from src.utils.file_io import atomic_save, relative_path
from src.utils.devices import resolve_device
from src.utils.scoring import PATCH_MICROBATCH_SIZE, classifier_inputs, inputs_to_device, select_inputs

MIN_DELTA = 1e-6
SCHEDULER_OPTIONS = {
    "mode": "min", "factor": .5, "patience": 20, "threshold": 1e-4,
    "threshold_mode": "rel", "cooldown": 0, "min_lr": 1e-6, "eps": 1e-8,
}

SEED = 77
MAX_EPOCHS = 2000
PATIENCE = 100


def fit_classifier(model, inputs, levels, training, validation, *,
                   optimizer, scheduler, loss_fn, epochs, batch_size, generator, writer):
    best_loss, best_epoch, best_state = float("inf"), 0, None
    patches = isinstance(inputs, dict) and inputs["embeddings"].ndim == 3
    train_x, train_y = select_inputs(inputs, training), levels[training]
    val_x, val_y = select_inputs(inputs, validation), levels[validation]
    writer.add_scalar("scheduler/learning_rate", optimizer.param_groups[0]["lr"], 0)
    for epoch in range(1, epochs + 1):
        model.train()
        batches = ((train_x, train_y),)
        if batch_size < len(train_y):
            order = torch.randperm(len(train_y), generator=generator).to(train_y.device)
            batches = ((select_inputs(train_x, indices), train_y[indices]) for indices in order.split(batch_size))
        loss_sum = torch.zeros((), device=train_y.device)
        for batch_x, batch_y in batches:
            optimizer.zero_grad(set_to_none=True)
            if patches:
                for offset in range(0, len(batch_y), PATCH_MICROBATCH_SIZE):
                    selection = slice(offset, offset + PATCH_MICROBATCH_SIZE)
                    micro_y = batch_y[selection]
                    objective = loss_fn(model(select_inputs(batch_x, selection)), micro_y)
                    (objective * (len(micro_y) / len(batch_y))).backward()
                    loss_sum += objective.detach() * len(micro_y)
            else:
                objective = loss_fn(model(batch_x), batch_y)
                objective.backward()
                loss_sum += objective.detach() * len(batch_y)
            optimizer.step()
        train_loss = (loss_sum / len(train_y)).item()
        model.eval()
        with torch.no_grad():
            if patches:
                val_sum = torch.zeros((), device=val_y.device)
                for offset in range(0, len(val_y), PATCH_MICROBATCH_SIZE):
                    selection = slice(offset, offset + PATCH_MICROBATCH_SIZE)
                    micro_y = val_y[selection]
                    val_sum += loss_fn(model(select_inputs(val_x, selection)), micro_y) * len(micro_y)
                val_loss = (val_sum / len(val_y)).item()
            else:
                val_loss = loss_fn(model(val_x), val_y).item()
        if not math.isfinite(val_loss):
            raise ValueError("Validation loss is nonfinite.")
        scheduler.step(val_loss)
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/validation", val_loss, epoch)
        writer.add_scalar("scheduler/learning_rate", optimizer.param_groups[0]["lr"], epoch)
        print(f"epoch={epoch} loss={train_loss:.4f} val_loss={val_loss:.4f}", flush=True)
        if val_loss < best_loss - MIN_DELTA:
            best_loss, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    return best_state, best_epoch, best_loss, epoch


def fit_image_normalization(model, inputs, training):
    indices = inputs["image_indices"][training]
    valid = inputs["mask"][training]
    counts = torch.bincount(indices[valid], minlength=len(inputs["embeddings"])).double()
    if inputs["embeddings"].ndim == 3:
        values = inputs["embeddings"]
        total = torch.zeros(values.shape[-1], dtype=torch.float64)
        squared = torch.zeros_like(total)
        used = torch.nonzero(counts, as_tuple=True)[0]
        for selection in used.split(16):
            chunk = values.index_select(0, selection).double()
            weights = counts[selection, None]
            total += (chunk.sum(1) * weights).sum(0)
            squared += (chunk.square().sum(1) * weights).sum(0)
        count = counts.sum() * values.shape[1]
        mean = total / count
        variance = (squared / count - mean.square()).clamp_min(0)
    else:
        values = inputs["embeddings"].double()
        mean = values.T @ counts / counts.sum()
        variance = (values - mean).square().T @ counts / counts.sum()
    with torch.no_grad():
        model.image_mean.copy_(mean)
        model.image_std.copy_(variance.sqrt().clamp_min(1e-5))


def train(args):
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    needs_intrinsics = args.model != "dinov2" or args.pose_encoding in {"prope", "prope-patches"}
    samples = load_actions(args.dataset, args.views_root, require_intrinsics=needs_intrinsics)
    groups, assignments = object_splits(samples, args.seed, args.split_file)
    training = groups["train"]
    batch_size = min(args.batch_size or len(training), len(training))
    steps_per_epoch = math.ceil(len(training) / batch_size)
    gains = signed_gains(samples)
    calibration = GainTiers.fit(gains[training])
    levels = calibration.levels(gains).to(device)

    store = (FeatureStore(args.features) if args.model == "lvsm" else
             DINOv2PatchFeatureStore(args.features) if args.pose_encoding == "prope-patches" else
             DINOv2FeatureStore(args.features) if args.model == "dinov2" else None)
    if args.model == "lvsm" and store.spec.get("name") != "lvsm":
        raise ValueError("The LVSM classifier requires an LVSM feature cache.")
    inputs = classifier_inputs(samples, store, include_intrinsics=args.pose_encoding in {"prope", "prope-patches"})
    embedding_dim = (store.spec["embedding_dim"] if args.model == "dinov2" else
                     inputs.shape[1] if store is not None else 0)
    config = {"format": "gain_classifier_v1", "model_kind": args.model, "loss": args.loss,
              "embedding_dim": embedding_dim,
              "db_cutoffs": calibration.cutoffs, "db_representatives": calibration.representatives}
    model = create_classifier(args.model, embedding_dim, args.pose_encoding).to(device)
    if store is not None:
        config.update(backbone_spec=store.spec, feature_identity=store.identity)
        if args.model == "dinov2":
            fit_image_normalization(model, inputs, training)
            config.update(pose_encoding=args.pose_encoding, head_version="dinov2-view-pose-v1")
        else:
            mean = inputs[training].mean(0)
            std = inputs[training].std(0, unbiased=False).clamp_min(1e-5)
            inputs = (inputs - mean) / std
            config.update(input_mean=mean, input_std=std)

    counts = torch.bincount(levels[training], minlength=CLASSES).float() + .5
    output_layer = model[-1] if args.model == "lvsm" else model.correction[-1]
    with torch.no_grad():
        output_layer.bias.copy_((counts / counts.sum()).log())
    paths = {"dataset_path": args.dataset, "views_root": args.views_root, "features_path": args.features,
             "backbone_checkpoint": store.backbone_path if args.model == "lvsm" else None}
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **SCHEDULER_OPTIONS)
    loss_fn = partial(classification_loss, loss=args.loss, label_smoothing=args.label_smoothing)
    hyperparameters = {
        "model_kind": args.model, "architecture": str(model),
        "pose_encoding": args.pose_encoding if args.model == "dinov2" else None,
        "loss": args.loss, "label_smoothing": args.label_smoothing,
        "seed": args.seed, "epochs": args.epochs,
        "requested_batch_size": args.batch_size, "train_batch_size": batch_size,
        "optimizer_steps_per_epoch": steps_per_epoch,
        "optimizer": {"name": type(optimizer).__name__, **optimizer.defaults},
        "scheduler": {"name": type(scheduler).__name__, **SCHEDULER_OPTIONS},
        "early_stopping": {"patience": PATIENCE, "min_delta": MIN_DELTA},
    }
    if args.pose_encoding == "prope-patches":
        hyperparameters["microbatch_size"] = min(batch_size, PATCH_MICROBATCH_SIZE)
    tensorboard_root = args.output.parent / "tensorboard"
    tensorboard_root.mkdir(parents=True, exist_ok=True)
    tensorboard_dir = Path(mkdtemp(prefix=f"{args.output.stem}-", dir=tensorboard_root))
    log_paths = {**paths, "split_file": args.split_file, "output": args.output, "tensorboard": tensorboard_dir}
    run_config = {
        "hyperparameters": hyperparameters,
        "device": str(device), "torch_version": str(torch.__version__),
        "paths": {name: str(path.resolve()) for name, path in log_paths.items() if path is not None},
        "split_objects": assignments,
        "samples": {name: len(indices) for name, indices in groups.items()},
    }
    if store is not None:
        run_config.update(backbone_spec=store.spec, feature_identity=store.identity)
    print(json.dumps({"run_config": run_config}, indent=2), flush=True)

    with SummaryWriter(log_dir=str(tensorboard_dir), flush_secs=10) as writer:
        state, best_epoch, validation_loss, epochs_run = fit_classifier(
            model, inputs_to_device(inputs, device), levels, training, groups["validation"],
            optimizer=optimizer, scheduler=scheduler, loss_fn=loss_fn, epochs=args.epochs,
            batch_size=batch_size, generator=torch.Generator().manual_seed(args.seed), writer=writer,
        )

    progress = {"epochs_run": epochs_run, "optimizer_steps": epochs_run * steps_per_epoch}
    config.update({name: relative_path(path, args.output.parent) for name, path in paths.items() if path is not None})
    config.update(model=state, best_epoch=best_epoch, validation_loss=validation_loss, seed=args.seed,
                  label_smoothing=args.label_smoothing, hyperparameters=hyperparameters,
                  splits={"objects": assignments, "sample_ids": {
                      name: [sample_key(samples[i]) for i in indices] for name, indices in groups.items()}},
                  sample_signatures=observation_signatures(samples, include_images=store is not None), **progress)
    atomic_save(config, args.output)
    print(json.dumps({"checkpoint": str(args.output), "loss": args.loss, "best_epoch": best_epoch,
                      "label_smoothing": args.label_smoothing, "validation_loss": validation_loss,
                      "samples": run_config["samples"], **progress}, indent=2))
    return args.output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--views-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", choices=("lvsm", "pose-only", "dinov2"), default="lvsm")
    parser.add_argument("--pose-encoding", choices=("none", "ape", "relative", "prope", "prope-patches"), default="none",
                        help="DINOv2 camera-pose encoding (default: none).")
    parser.add_argument("--loss", choices=("softmax-ce", "ordinal-bce"), default="softmax-ce")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="Fraction of the target distribution mixed with uniform tiers (0 to 1, default: 0).")
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, help="Training batch size (default: full training split).")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if (args.features is not None) != (args.model in {"lvsm", "dinov2"}):
        parser.error("--features is required for lvsm and dinov2, and unused for pose-only training.")
    if args.model != "dinov2" and args.pose_encoding != "none":
        parser.error("--pose-encoding is only available for the DINOv2 model.")
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if not 0 <= args.label_smoothing <= 1:
        parser.error("--label-smoothing must be between 0 and 1.")
    return train(args)


if __name__ == "__main__":
    main()
