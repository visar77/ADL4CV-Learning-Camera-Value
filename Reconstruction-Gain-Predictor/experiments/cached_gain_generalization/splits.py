"""Cross-validation designs with explicit physical acquisition boundaries."""
from collections import defaultdict
import random

import numpy as np
import torch

from gain_predictor.data.records import sample_key


SPLIT_NAMES = ("train", "validation", "test")


def view_folds(samples, cameras):
    """Balance counts of held-out candidate IDs per context without reading any gains."""
    by_context = defaultdict(set)
    for sample in samples:
        _, candidate = cameras[sample_key(sample)]
        by_context[(sample.scene_id, sample.experiment_id)].add(candidate)
    # Equivalent camera schedules across scenes get one vote in constructing folds.
    schedules = sorted({tuple(sorted(ids)) for ids in by_context.values()})
    all_ids = sorted({index for schedule in schedules for index in schedule})
    incidence = np.array([[i in schedule for i in all_ids] for schedule in schedules], dtype=int)
    rng = np.random.default_rng(77)
    best_cost = float("inf")
    for _ in range(2048):
        assignments = rng.permutation(len(all_ids)) % 5
        counts = incidence @ np.eye(5, dtype=int)[assignments]
        # Prefer at least two candidate actions in a test slate for ranking.
        cost = int((counts < 2).sum()) * 5 + float(np.square(counts - counts.mean(1, keepdims=True)).sum())
        if cost < best_cost:
            best_cost, best_assignments = cost, assignments.copy()
    return dict(zip(all_ids, map(int, best_assignments)))


def assign_folds(values, seed=77):
    ordered = sorted(set(values))
    random.Random(seed).shuffle(ordered)
    n_folds = min(5, len(ordered))
    return {value: i % n_folds for i, value in enumerate(ordered)}


def make_folds(samples, cameras, scope_indices, protocol, view_assignment):
    def key(sample):
        if protocol == "views":
            return cameras[sample_key(sample)][1]
        if protocol == "experiments":
            return sample.experiment_id
        if protocol == "contexts":
            return (sample.scene_id, sample.experiment_id)
        return sample.scene_id

    labels = [key(samples[i]) for i in scope_indices]
    if protocol == "views":
        assignment = view_assignment
    elif protocol == "contexts":
        assignment = {}
        by_scene = defaultdict(set)
        for scene, experiment in labels:
            by_scene[scene].add(experiment)
        for scene, experiments in by_scene.items():
            seed = 77 + sum((i + 1) * ord(char) for i, char in enumerate(scene))
            assignment.update({(scene, name): fold for name, fold in assign_folds(experiments, seed).items()})
    else:
        assignment = assign_folds(labels)
    buckets = defaultdict(list)
    for index, label in zip(scope_indices, labels):
        buckets[assignment[label]].append(index)
    assert set(buckets) == set(range(len(buckets))) and len(buckets) >= 3
    for fold in range(len(buckets)):
        validation = (fold + 1) % len(buckets)
        split = (
            [index for k, indices in sorted(buckets.items()) if k not in (fold, validation) for index in indices],
            buckets[validation],
            buckets[fold],
        )
        assert all(split)
        audit = audit_split(samples, cameras, protocol, split, key)
        yield fold, tuple(torch.tensor(indices) for indices in split), audit


def audit_split(samples, cameras, protocol, split, group_key):
    held = [{group_key(samples[i]) for i in indices} for indices in split]
    physical_contexts = [
        {(samples[i].scene_id, tuple(sorted(cameras[sample_key(samples[i])][0]))) for i in indices}
        for indices in split
    ]
    assert not (held[0] & held[1] or held[0] & held[2] or held[1] & held[2])
    if protocol != "views":
        assert not any(physical_contexts[a] & physical_contexts[b] for a, b in ((0, 1), (0, 2), (1, 2)))
    train_rgb = {p for i in split[0] for p in samples[i].image_paths}
    test_rgb = {p for i in split[2] for p in samples[i].image_paths}
    train_experiments = {samples[i].experiment_id for i in split[0]}
    train_scenes = {samples[i].scene_id for i in split[0]}
    train_candidates = {(samples[i].scene_id, cameras[sample_key(samples[i])][1]) for i in split[0]}
    test_candidates = [(samples[i].scene_id, cameras[sample_key(samples[i])][1]) for i in split[2]]
    training_rgb_indices = {(samples[i].scene_id, j) for i in split[0]
                            for j in cameras[sample_key(samples[i])][0]}
    return {
        "units": {name: sorted(group) for name, group in zip(SPLIT_NAMES, held)},
        "actions": dict(zip(SPLIT_NAMES, map(len, split))),
        "contexts": {name: len(group) for name, group in zip(SPLIT_NAMES, physical_contexts)},
        "test_contexts_shared_with_train": len(physical_contexts[0] & physical_contexts[2]),
        "test_context_images_shared_with_train": len(train_rgb & test_rgb),
        "test_context_images": len(test_rgb),
        "test_actions_with_experiment_seen_in_train": sum(
            samples[i].experiment_id in train_experiments for i in split[2]),
        "test_actions_with_scene_seen_in_train": sum(samples[i].scene_id in train_scenes for i in split[2]),
        "test_actions_with_candidate_as_train_context_rgb": sum(x in training_rgb_indices for x in test_candidates),
        "test_actions_with_candidate_as_train_candidate": sum(x in train_candidates for x in test_candidates),
        "sample_ids": {name: [sample_key(samples[i]) for i in indices]
                       for name, indices in zip(SPLIT_NAMES, split)},
    }
