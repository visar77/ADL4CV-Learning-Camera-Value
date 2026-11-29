"""Reuse the earlier view/context grouping and the exact earlier scene folds."""
from collections import defaultdict
from types import SimpleNamespace


from gain_predictor.data.records import sample_key
from splits import make_folds, view_folds
from train_study import designs


PARTITIONS = ("train", "validation", "test")


def action_samples(rows):
    samples, cameras = [], {}
    for row in rows:
        base = tuple(i for i in row["train_indices"] if i != row["candidate_index"])
        sample = SimpleNamespace(scene_id=row["scene"], experiment_id=row["experiment"],
                                 candidate_id=row["candidate"],
                                 image_paths=tuple(f"{row['scene']}/{i:03}.png" for i in base))
        samples.append(sample)
        cameras[sample_key(sample)] = (base, row["candidate_index"])
    return samples, cameras


def build_splits(rows, historical):
    samples, cameras = action_samples(rows)
    view_assignment = view_folds(samples, cameras)
    splits = defaultdict(list)
    audits = {}
    for protocol in ("views", "contexts"):
        for fold, indices, audit in make_folds(samples, cameras, list(range(len(samples))),
                                                protocol, view_assignment):
            # Sort train indices so each physical context is contiguous for the
            # existing context-residual regression baseline.
            action_ids = {partition: sorted(idx.tolist()) for partition, idx in zip(PARTITIONS, indices)}
            splits[protocol, fold].append({"size": "full", "repeat": 0, **action_ids})
            audits[f"{protocol}_{fold}"] = {k: v for k, v in audit.items() if k != "sample_ids"}

    all_scenes = {row["scene"] for row in rows}
    for design in designs(all_scenes, historical):
        indices = {name: [i for i, row in enumerate(rows) if row["scene"] in design[name]]
                   for name in PARTITIONS}
        splits[design["protocol"], design["fold"]].append(
            {"size": design["size"], "repeat": design["repeat"], **indices}
        )
    for key, sizes in splits.items():
        reference = next(item for item in sizes if item["size"] == "full")
        dev, val, test = map(set, (reference[name] for name in PARTITIONS))
        if len(dev | val | test) != len(rows) or dev & val or val & test or dev & test:
            raise ValueError(f"Partition overlap or gaps in {key}.")
        for trial in sizes:
            if (not set(trial["train"]) <= dev or set(trial["validation"]) != val
                    or set(trial["test"]) != test):
                raise ValueError(f"A learning-curve split changed its reference, validation, or test set: {key}.")
        if key[0] in ("all_objects", "historical_nine"):
            objects = [{rows[i]["scene"] for i in ids} for ids in (dev, val, test)]
            if objects[0] & objects[1] or objects[1] & objects[2] or objects[0] & objects[2]:
                raise ValueError(f"A held-out object appears in multiple splits: {key}.")
    for protocol in ("views", "contexts", "all_objects", "historical_nine"):
        tests = [idx for (kind, _), values in splits.items() if kind == protocol
                 for idx in values[0]["test"]]
        expected = {i for i, row in enumerate(rows)
                    if protocol != "historical_nine" or row["scene"] not in historical}
        if set(tests) != expected or len(tests) != len(expected):
            raise ValueError(f"Test-fold coverage or overlap in {protocol}.")
    return splits, audits, view_assignment
