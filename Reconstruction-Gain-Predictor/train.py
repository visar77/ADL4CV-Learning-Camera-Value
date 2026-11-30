"""Train a gain classifier on frozen LVSM embeddings or camera poses."""
import argparse
import json
import math
from pathlib import Path

import torch

from lvsm_features import FeatureStore
from src.data.records import sample_key, signed_gains
from src.data.splits import load_actions, object_splits, observation_signatures
from src.models.classifier import (
    CLASSES, GainTiers, classification_loss, create_classifier, ranked_probability_score,
)
from src.utils.file_io import atomic_save, relative_path
from src.utils.devices import resolve_device
from src.utils.scoring import classifier_inputs

SEED = 77
MAX_EPOCHS = 140
PATIENCE = 20


def fit_classifier(model, inputs, levels, training, validation, loss, epochs):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=6, min_lr=1e-5)
    best_rps, best_epoch, best_state = float("inf"), 0, None
    train_x, train_y = inputs[training], levels[training]
    val_x, val_y = inputs[validation], levels[validation]
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        objective = classification_loss(model(train_x), train_y, loss)
        objective.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            rps = ranked_probability_score(model(val_x).softmax(dim=1), val_y).item()
        if not math.isfinite(rps):
            raise ValueError("Validation RPS is nonfinite.")
        scheduler.step(rps)
        if rps < best_rps - 1e-6:
            best_rps, best_epoch = rps, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    return best_state, best_epoch, best_rps


def train(args):
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    samples = load_actions(args.dataset, args.views_root)
    groups, assignments = object_splits(samples, args.seed, args.split_file)
    training = groups["train"]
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
    model = create_classifier(args.model, config["embedding_dim"]).to(device)
    if store is not None:
        mean = inputs[training].mean(0)
        std = inputs[training].std(0, unbiased=False).clamp_min(1e-5)
        inputs = (inputs - mean) / std
        config.update(input_mean=mean, input_std=std, backbone_spec=store.spec, feature_identity=store.identity)

    counts = torch.bincount(levels[training], minlength=CLASSES).float() + .5
    output_layer = model[-1] if store is not None else model.correction[-1]
    with torch.no_grad():
        output_layer.bias.copy_((counts / counts.sum()).log())
    state, best_epoch, validation_rps = fit_classifier(
        model, inputs.to(device), levels, training, groups["validation"], args.loss, args.epochs,
    )

    paths = {"dataset_path": args.dataset, "views_root": args.views_root, "features_path": args.features,
             "backbone_checkpoint": store.backbone_path if store is not None else None}
    config.update({name: relative_path(path, args.output.parent) for name, path in paths.items() if path is not None})
    config.update(model=state, best_epoch=best_epoch, validation_rps=validation_rps, seed=args.seed,
                  splits={"objects": assignments, "sample_ids": {
                      name: [sample_key(samples[i]) for i in indices] for name, indices in groups.items()}},
                  sample_signatures=observation_signatures(samples, include_images=store is not None))
    atomic_save(config, args.output)
    print(json.dumps({"checkpoint": str(args.output), "best_epoch": best_epoch, "validation_rps": validation_rps,
                      "samples": {name: len(indices) for name, indices in groups.items()}}, indent=2))
    return args.output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--views-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", choices=("lvsm", "pose-only"), default="lvsm")
    parser.add_argument("--loss", choices=("softmax-ce", "ordinal-bce"), default="softmax-ce")
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if (args.features is not None) != (args.model == "lvsm"):
        parser.error("--features is required for lvsm training and unused for pose-only training.")
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    return train(args)


if __name__ == "__main__":
    main()
