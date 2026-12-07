"""Fit LVSM-only, DA3-only and fused heads using portable caches on CPU."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from lvsm_features import FeatureStore
from src.data.records import digest, sample_key, signed_gains
from src.data.splits import load_actions, object_splits
from src.models.classifier import CLASSES, GainTiers, classification_loss, ranked_probability_score
from src.models.heads import FeatureGainHead
from src.utils.file_io import atomic_save, file_sha256
from train import fit_classifier, SCHEDULER_OPTIONS
from .extract import check_rows
from .geometry import COLUMNS


def load_inputs(args):
    cache = torch.load(args.da3, weights_only=True, map_location="cpu")
    if (cache.get("format") != "fastgs_da3_geometry_v1" or digest(cache["spec"]) != cache["identity"]
            or cache["spec"]["columns"] != COLUMNS or digest(cache["action_keys"]) != cache["selection"]):
        raise ValueError("Invalid DA3 cache format, descriptor columns or identity.")
    if file_sha256(args.dataset) != cache["manifest_sha256"]:
        raise ValueError("Supply the exact manifest used for extraction.")
    if cache["scope"] != ("smoke" if args.smoke else "full"):
        raise ValueError("Use --smoke only with a smoke cache. Full runs require the complete cache.")
    keys = cache["action_keys"]
    # Rebase paths consistently for deduplication. No source image access is needed.
    samples = load_actions(args.dataset, Path("/views"))
    if args.smoke:
        samples = [s for s in samples if sample_key(s) in keys]
    if set(keys) != {sample_key(s) for s in samples}:
        raise ValueError("Action IDs differ between the manifest and DA3 cache.")
    check_rows(cache["features"], keys.values())
    ordered = [keys[sample_key(s)] for s in samples]
    geometry = torch.stack([cache["features"][k] for k in ordered])
    store = FeatureStore(args.lvsm)
    if store.spec.get("name") != "lvsm":
        raise ValueError("Supply the matching frozen LVSM cache.")
    other = store.bundle["features"]
    if any(k not in other for k in ordered):
        raise ValueError("LVSM lacks a DA3 input fingerprint. Check the source images and cameras.")
    lvsm = torch.stack([other[k] for k in ordered]).float()
    if lvsm.ndim != 2 or not torch.isfinite(lvsm).all():
        raise ValueError("LVSM features must be finite vectors.")
    return samples, {"lvsm": lvsm, "da3": geometry, "lvsm+da3": torch.cat([lvsm, geometry], 1)}, {
        "da3": cache["identity"], "lvsm": store.identity, "selection": cache["selection"],
        "manifest_sha256": cache["manifest_sha256"], "scope": cache["scope"]}


def paired_intervals(hits, object_ids):
    """Resample held-out objects jointly across heads and seeds, weighting each action equally."""
    _, inverse = np.unique(object_ids, return_inverse=True)
    sizes = np.bincount(inverse)
    draws = np.random.default_rng(77).integers(len(sizes), size=(2000, len(sizes)))
    comparisons = {}
    for name in ("da3", "lvsm+da3"):
        delta = (np.mean(hits[name], axis=0) - np.mean(hits["lvsm"], axis=0)) * 100
        totals = np.stack([np.bincount(inverse, weights=column) for column in delta.T], axis=1)
        bootstrap = totals[draws].sum(1) / sizes[draws].sum(1)[:, None]
        comparisons[name] = {metric: {"delta_pp": delta[:, i].mean(),
                                      "ci95_pp": np.quantile(bootstrap[:, i], [.025, .975]).tolist() if len(sizes) > 1 else None}
                             for i, metric in enumerate(("top1", "top2"))}
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/fastgs-all/all-psnr.jsonl"))
    parser.add_argument("--lvsm", type=Path, default=Path("data/fastgs-all/features.pt"))
    parser.add_argument("--da3", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[77, 78, 79])
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs and unique fit seeds.")
    samples, matrices, provenance = load_inputs(args)
    groups, objects = object_splits(samples, 77, args.split_file)
    training = groups["train"]
    gains = signed_gains(samples)
    tiers = GainTiers.fit(gains[training])
    levels = tiers.levels(gains)
    args.output.mkdir(parents=True, exist_ok=True)
    runs, hits = [], {}
    for name, raw in matrices.items():
        center = raw[training].mean(0)
        std = raw[training].std(0, unbiased=False).clamp_min(1e-5)
        inputs = (raw - center) / std
        hits[name] = []
        for seed in args.seeds:
            torch.manual_seed(seed)
            model = FeatureGainHead(inputs.shape[1], dropout=.2, hidden_dim=32, output_dim=CLASSES)

            def objective(logits, labels):
                if model.training:
                    return classification_loss(logits, labels, loss="softmax-ce", label_smoothing=.1)
                return ranked_probability_score(logits.softmax(dim=1), labels)

            counts = torch.bincount(levels[training], minlength=CLASSES).float() + .5
            with torch.no_grad():
                model[-1].bias.copy_((counts / counts.sum()).log())
            optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.1)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **SCHEDULER_OPTIONS)
            with SummaryWriter(str(args.output / "logs" / f"{name}-{seed}")) as writer:
                state, epoch, rps, _ = fit_classifier(
                    model, inputs, levels, training, groups["validation"], optimizer=optimizer, scheduler=scheduler,
                    loss_fn=objective, epochs=args.epochs, batch_size=128,
                    generator=torch.Generator().manual_seed(seed), writer=writer)
            model.load_state_dict(state)
            model.eval()
            row = dict(head=name, seed=seed, best_epoch=epoch, validation_rps=rps)
            with torch.no_grad():
                for partition in ("validation", "test"):
                    idx = groups[partition]
                    ranked = model(inputs[idx]).argsort(dim=1, descending=True, stable=True)[:, :2]
                    correct = ranked == levels[idx, None]
                    pair = torch.stack((correct[:, 0], correct.any(1)), dim=1)
                    row[partition] = dict(zip(("top1", "top2"), pair.float().mean(0).tolist()))
                    if partition == "test":
                        hits[name].append(pair.numpy())
            atomic_save(dict(format="fastgs_da3_head_v1", head=name, model=state, input_mean=center,
                             input_std=std, db_cutoffs=tiers.cutoffs, db_representatives=tiers.representatives,
                             split_objects=objects, caches=provenance, result=row), args.output / f"{name}-{seed}.pt")
            runs.append(row)
    summary = {name: {metric: mean(r["test"][metric] for r in runs if r["head"] == name)
                      for metric in ("top1", "top2")} for name in matrices}
    report = dict(caches=provenance, samples={k: len(v) for k, v in groups.items()}, split_objects=objects,
                  seeds=args.seeds, epochs=args.epochs, runs=runs, test_mean=summary,
                  paired_vs_lvsm=paired_intervals(hits, [samples[i].scene_id for i in groups["test"]]))
    path = args.output / "results.json"
    temporary = path.with_suffix(".json.part")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
