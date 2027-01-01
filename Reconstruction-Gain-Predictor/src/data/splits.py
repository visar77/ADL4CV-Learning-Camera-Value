"""Prepare physical camera actions and group them by held-out object."""
from pathlib import Path
import json
import random

import torch

from .records import context_key, deduplicate_samples, digest, require_calibration, sample_key
from src.utils.file_io import image_hashes
from src.utils.manifest import load_manifest

PARTITIONS = ("train", "validation", "test")


def load_actions(dataset, views_root=None, redundant=False):
    """redundant: keep the renderer's redundancy controls, candidates that repeat a context camera and gain 0 dB."""
    samples = [s for s in load_manifest(dataset, views_root=views_root)
               if redundant or s.label_kind != "redundancy_control"]
    if not samples:
        raise ValueError("The manifest has no scored candidate actions.")
    require_calibration(samples)
    if any(s.base_psnr is None or s.candidate_psnr is None for s in samples):
        raise ValueError("Classification requires both base and candidate PSNR for each action.")
    return deduplicate_samples(samples, average_base=True)


def object_splits(samples, seed, split_file=None):
    objects = sorted({sample.scene_id for sample in samples})
    if len(objects) < 3:
        raise ValueError("Training requires at least three objects for disjoint train, validation, and test splits.")
    if split_file is None:
        random.Random(seed).shuffle(objects)
        size = max(1, round(len(objects) * .1))
        assignments = dict(zip(PARTITIONS, (objects[:-2 * size], objects[-2 * size:-size], objects[-size:])))
    else:
        assignments = json.loads(Path(split_file).read_text())
        if (not isinstance(assignments, dict) or set(assignments) != set(PARTITIONS)
                or any(not isinstance(v, list) or not v or not all(isinstance(x, str) for x in v)
                       for v in assignments.values())):
            raise ValueError("Provide nonempty train, validation, and test lists of object names.")
        listed = [scene for partition in PARTITIONS for scene in assignments[partition]]
        if len(set(listed)) != len(listed) or set(listed) != set(objects):
            raise ValueError("The split file must assign every object exactly once.")
    groups = {name: [] for name in PARTITIONS}
    partition_by_object = {scene: name for name, scenes in assignments.items() for scene in scenes}
    for i, sample in enumerate(samples):
        groups[partition_by_object[sample.scene_id]].append(i)
    return groups, assignments


def view_sets(samples, rows):
    """Rows as [view set, candidate]. The ranking loss compares the candidates of a set."""
    sets = {}
    for row in rows:
        sets.setdefault(context_key(samples[row]), []).append(row)
    if len({len(members) for members in sets.values()}) != 1:
        raise ValueError("Every view set must have the same number of candidates.")
    return torch.tensor(list(sets.values()))


def restore_test(samples, checkpoint):
    by_id = {sample_key(sample): sample for sample in samples}
    ids = checkpoint["splits"]["sample_ids"]["test"]
    try:
        selected = [by_id[key] for key in ids]
    except KeyError as error:
        raise ValueError("Manifest is missing an action from the saved test split.") from error
    actual = observation_signatures(selected, include_images=checkpoint["model_kind"] == "lvsm")
    expected = checkpoint["sample_signatures"]
    if any(expected.get(key) != signature for key, signature in actual.items()):
        raise ValueError("Test actions or source images changed since training.")
    return selected


def observation_signatures(samples, *, include_images=True):
    """Validate observations and image contents without binding them to a machine path."""
    hashes = image_hashes(samples) if include_images else None
    signatures = {}
    for sample in samples:
        record = sample.to_json()
        record.pop("context_image_paths")
        record.pop("source_results")
        record.pop("path_base", None)
        if hashes is not None:
            record["image_contents"] = [hashes[str(p)] for p in sample.image_paths]
        signatures[sample_key(sample)] = digest(record)
    return signatures
