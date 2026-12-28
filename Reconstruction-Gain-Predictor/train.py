"""Train a gain classifier on frozen LVSM embeddings or camera poses."""
import argparse
import json
import math
from functools import partial
from pathlib import Path
from tempfile import mkdtemp

import torch
from torch.utils.tensorboard import SummaryWriter

from lvsm_features import FeatureStore
from src.data.lvsm_augmentation import JitteredLVSMFeatures, find_lvsm_weights
from src.data.records import digest, sample_key, signed_gains
from src.data.splits import load_actions, object_splits, observation_signatures
from src.models.classifier import (CLASSES, DROPOUT, GainTiers, classification_loss, create_classifier,
                                   ranked_probability_score)
from src.utils.file_io import atomic_save, file_sha256, relative_path
from src.utils.devices import resolve_device
from src.utils.scoring import classifier_inputs

MIN_DELTA = 1e-6
SCHEDULER_OPTIONS = {
    "mode": "min", "factor": .5, "patience": 20, "threshold": 1e-4,
    "threshold_mode": "rel", "cooldown": 0, "min_lr": 1e-6, "eps": 1e-8,
}

SEED = 77
MAX_EPOCHS = 2000
PATIENCE = 100


def fit_classifier(model, inputs, levels, training, validation, *,
                   optimizer, scheduler, loss_fn, epochs, batch_size, generator, writer,
                   validation_fn=None, epoch_inputs=None, resume_state=None, save_epoch=None):
    best_loss, best_epoch, best_state = float("inf"), 0, None
    clean_train_x, train_y = inputs[training], levels[training]
    val_x, val_y = inputs[validation], levels[validation]
    metric = validation_fn or loss_fn
    completed = 0
    if resume_state is not None:
        completed = resume_state["epoch"]
        model.load_state_dict(resume_state["model"])
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        generator.set_state(resume_state["batch_rng"])
        torch.set_rng_state(resume_state["cpu_rng"])
        if inputs.is_cuda:
            torch.cuda.set_rng_state(resume_state["cuda_rng"], inputs.device)
        best_state = resume_state["best_model"]
        best_epoch, best_loss = resume_state["best_epoch"], resume_state["best_loss"]
    writer.add_scalar("scheduler/learning_rate", optimizer.param_groups[0]["lr"], completed)
    for epoch in range(completed + 1, epochs + 1):
        if completed - best_epoch >= PATIENCE:
            break
        train_x = clean_train_x
        if epoch_inputs is not None:
            train_x, receipt = epoch_inputs(epoch)
            if train_x.shape != clean_train_x.shape or not torch.isfinite(train_x).all():
                raise ValueError("Training augmentation returned invalid embeddings.")
            for name, value in receipt.items():
                writer.add_scalar(f"jitter/{name}", value, epoch)
            print(json.dumps({"jitter_epoch": epoch, **receipt}), flush=True)
        model.train()
        batches = ((train_x, train_y),)
        if batch_size < len(train_y):
            order = torch.randperm(len(train_y), generator=generator).to(train_x.device)
            batches = ((train_x[indices], train_y[indices]) for indices in order.split(batch_size))
        loss_sum = train_x.new_zeros(())
        for batch_x, batch_y in batches:
            optimizer.zero_grad(set_to_none=True)
            objective = loss_fn(model(batch_x), batch_y)
            objective.backward()
            optimizer.step()
            loss_sum += objective.detach() * len(batch_y)
        train_loss = (loss_sum / len(train_y)).item()
        model.eval()
        with torch.no_grad():
            val_loss = metric(model(val_x), val_y).item()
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
        completed = epoch
        if save_epoch is not None:
            save_epoch({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "best_model": best_state, "best_epoch": best_epoch,
                        "best_loss": best_loss, "batch_rng": generator.get_state(), "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(inputs.device) if inputs.is_cuda else None})
    return best_state, best_epoch, best_loss, completed


def rps_metric(logits, levels):
    return ranked_probability_score(logits.softmax(dim=1), levels)


def train(args):
    device = resolve_device(args.device)
    jitter_device = resolve_device(args.lvsm_device) if args.pose_jitter_degrees else None
    torch.manual_seed(args.seed)
    samples = load_actions(args.dataset, args.views_root)
    groups, assignments = object_splits(samples, args.seed, args.split_file)
    training = groups["train"]
    batch_size = min(args.batch_size or len(training), len(training))
    steps_per_epoch = math.ceil(len(training) / batch_size)
    gains = signed_gains(samples)
    calibration = GainTiers.fit(gains[training])
    levels = calibration.levels(gains).to(device)

    store = FeatureStore(args.features) if args.model == "lvsm" else None
    if store is not None and store.spec.get("name") != "lvsm":
        raise ValueError("The LVSM classifier requires an LVSM feature cache.")
    inputs = classifier_inputs(samples, store)
    config = {"format": "gain_classifier_v1", "model_kind": args.model, "loss": args.loss,
              "embedding_dim": inputs.shape[1] if store is not None else 0,
              "db_cutoffs": calibration.cutoffs, "db_representatives": calibration.representatives}
    model = create_classifier(args.model, config["embedding_dim"], dropout=args.dropout).to(device)
    if store is not None:
        mean = inputs[training].mean(0)
        std = inputs[training].std(0, unbiased=False).clamp_min(1e-5)
        inputs = (inputs - mean) / std
        config.update(input_mean=mean, input_std=std, backbone_spec=store.spec, feature_identity=store.identity)

    counts = torch.bincount(levels[training], minlength=CLASSES).float() + .5
    output_layer = model[-1] if store is not None else model.correction[-1]
    with torch.no_grad():
        output_layer.bias.copy_((counts / counts.sum()).log())
    paths = {"dataset_path": args.dataset, "views_root": args.views_root, "features_path": args.features,
             "backbone_checkpoint": store.backbone_path if store is not None else None}
    epoch_inputs = None
    if jitter_device is not None:
        checkpoint = find_lvsm_weights(store, args.lvsm_checkpoint)
        paths["backbone_checkpoint"] = checkpoint
        augmented = JitteredLVSMFeatures(
            [samples[i] for i in training], args.views_root, store.spec, checkpoint,
            degrees=args.pose_jitter_degrees, seed=args.seed, device=jitter_device,
            candidate_batch_size=args.jitter_candidate_batch_size,
        )

        def epoch_inputs(epoch):
            raw, receipt = augmented(epoch)
            return ((raw - mean) / std).to(device), receipt

    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **SCHEDULER_OPTIONS)
    loss_fn = partial(classification_loss, loss=args.loss, label_smoothing=args.label_smoothing)
    hyperparameters = {
        "model_kind": args.model, "architecture": str(model),
        "loss": args.loss, "label_smoothing": args.label_smoothing,
        "dropout": args.dropout, "validation_metric": args.validation_metric,
        "seed": args.seed, "epochs": args.epochs,
        "requested_batch_size": args.batch_size, "train_batch_size": batch_size,
        "optimizer_steps_per_epoch": steps_per_epoch,
        "optimizer": {"name": type(optimizer).__name__, **optimizer.defaults},
        "scheduler": {"name": type(scheduler).__name__, **SCHEDULER_OPTIONS},
        "early_stopping": {"patience": PATIENCE, "min_delta": MIN_DELTA},
    }
    resume_state = save_epoch = None
    state_path = None
    if jitter_device is not None:
        hyperparameters["pose_jitter"] = {"max_degrees": args.pose_jitter_degrees, "lvsm_device": jitter_device,
                                         "candidate_batch_size": args.jitter_candidate_batch_size,
                                         "precision": augmented.precision,
                                         "orbit_identity": augmented.orbit_identity, "version": 1}
        state_path = args.output.with_suffix(".resume.pt")
        identity = digest({"dataset": file_sha256(args.dataset), "feature_cache": file_sha256(args.features),
                           "split": assignments, "hyperparameters": hyperparameters, "device": device,
                           "torch_version": str(torch.__version__), "threads": torch.get_num_threads()})
        if args.resume:
            resume_state = torch.load(state_path, map_location="cpu", weights_only=True)
            if resume_state.get("identity") != identity:
                raise ValueError("Resume state does not match the dataset, split, or training settings.")

        def save_epoch(progress):
            atomic_save({"identity": identity, **progress}, state_path)

    tensorboard_root = args.output.parent / "tensorboard"
    tensorboard_root.mkdir(parents=True, exist_ok=True)
    tensorboard_dir = Path(mkdtemp(prefix=f"{args.output.stem}-", dir=tensorboard_root))
    log_paths = {**paths, "split_file": args.split_file, "output": args.output, "tensorboard": tensorboard_dir,
                 "resume_state": state_path}
    run_config = {
        "hyperparameters": hyperparameters,
        "device": str(device), "torch_version": str(torch.__version__),
        "paths": {name: str(path.resolve()) for name, path in log_paths.items() if path is not None},
        "resume_epoch": resume_state["epoch"] if resume_state is not None else 0,
        "split_objects": assignments,
        "samples": {name: len(indices) for name, indices in groups.items()},
    }
    if store is not None:
        run_config.update(backbone_spec=store.spec, feature_identity=store.identity)
    print(json.dumps({"run_config": run_config}, indent=2), flush=True)

    with SummaryWriter(log_dir=str(tensorboard_dir), flush_secs=10) as writer:
        state, best_epoch, validation_loss, epochs_run = fit_classifier(
            model, inputs.to(device), levels, training, groups["validation"],
            optimizer=optimizer, scheduler=scheduler, loss_fn=loss_fn, epochs=args.epochs,
            batch_size=batch_size, generator=torch.Generator().manual_seed(args.seed), writer=writer,
            validation_fn=rps_metric if args.validation_metric == "rps" else None,
            epoch_inputs=epoch_inputs, resume_state=resume_state, save_epoch=save_epoch,
        )

    progress = {"epochs_run": epochs_run, "optimizer_steps": epochs_run * steps_per_epoch}
    config.update({name: relative_path(path, args.output.parent) for name, path in paths.items() if path is not None})
    config.update(model=state, best_epoch=best_epoch, validation_loss=validation_loss, seed=args.seed,
                  label_smoothing=args.label_smoothing, dropout=args.dropout, hyperparameters=hyperparameters,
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
    parser.add_argument("--model", choices=("lvsm", "pose-only"), default="lvsm")
    parser.add_argument("--loss", choices=("softmax-ce", "ordinal-bce"), default="softmax-ce")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="Fraction of the target distribution mixed with uniform tiers (0 to 1, default: 0).")
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, help="Training batch size (default: full training split).")
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--validation-metric", choices=("loss", "rps"), default="loss")
    parser.add_argument("--pose-jitter-degrees", type=float, default=0.0,
                        help="Maximum train-only Fibonacci orbit perturbation, or 0 for cached training.")
    parser.add_argument("--lvsm-checkpoint", type=Path, help="Local weights for live jittered LVSM extraction.")
    parser.add_argument("--lvsm-device", default="auto", help="Device for live LVSM extraction.")
    parser.add_argument("--jitter-candidate-batch-size", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Resume jitter training after its last completed epoch.")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if (args.features is not None) != (args.model == "lvsm"):
        parser.error("--features is required for lvsm training and unused for pose-only training.")
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if not 0 <= args.label_smoothing <= 1:
        parser.error("--label-smoothing must be between 0 and 1.")
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be in [0, 1).")
    if not math.isfinite(args.pose_jitter_degrees) or args.pose_jitter_degrees < 0:
        parser.error("--pose-jitter-degrees must be finite and nonnegative.")
    if args.pose_jitter_degrees and (args.model != "lvsm" or args.views_root is None):
        parser.error("Pose jitter requires LVSM and an explicit --views-root.")
    if args.jitter_candidate_batch_size < 1:
        parser.error("--jitter-candidate-batch-size must be positive.")
    if args.resume and (not args.pose_jitter_degrees or not args.output.with_suffix(".resume.pt").is_file()):
        parser.error("--resume requires pose jitter and an existing .resume.pt beside the output.")
    if args.pose_jitter_degrees and not args.resume and args.output.with_suffix(".resume.pt").exists():
        parser.error("This output has completed epochs. Pass --resume or choose a fresh output.")
    return train(args)


if __name__ == "__main__":
    main()
