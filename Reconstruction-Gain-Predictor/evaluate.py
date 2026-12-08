"""Evaluate a classifier on its saved held-out objects."""
import argparse
import json
from pathlib import Path

import torch

from dinov2_features import DINOv2FeatureStore, DINOv2PatchFeatureStore
from lvsm_features import FeatureStore
from src.data.records import signed_gains
from src.data.splits import load_actions, restore_test
from src.models.classifier import GainTiers
from src.utils.checkpoints import load_run
from src.utils.devices import resolve_device
from src.utils.scoring import classify_batched, classifier_inputs, classification_metrics, inputs_to_device


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--views-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    run, model = load_run(args.checkpoint, device)
    dataset = args.dataset or run["dataset_path"]
    prope = run["model_kind"] == "dinov2" and run.get("pose_encoding") in {"prope", "prope-patches"}
    samples = restore_test(
        load_actions(dataset, args.views_root or run.get("views_root"),
                     require_intrinsics=run["model_kind"] != "dinov2" or prope), run,
    )
    store = None
    if run["model_kind"] in {"lvsm", "dinov2"}:
        store_type = (FeatureStore if run["model_kind"] == "lvsm" else
                      DINOv2PatchFeatureStore if run.get("pose_encoding") == "prope-patches" else
                      DINOv2FeatureStore)
        store = store_type(args.features or run["features_path"])
        if store.identity != run["feature_identity"]:
            raise ValueError("The feature cache does not match the classifier checkpoint.")
    elif args.features is not None:
        parser.error("--features is unused for pose-only evaluation.")
    with torch.inference_mode():
        prediction = classify_batched(model, inputs_to_device(classifier_inputs(samples, store,
                                                                                include_intrinsics=prope), device), run)
    gains = signed_gains(samples)
    tiers = GainTiers(run["db_cutoffs"], run["db_representatives"]).levels(gains)
    report = classification_metrics(samples, prediction, gains, tiers)
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    print(payload)
    return report


if __name__ == "__main__":
    main()
