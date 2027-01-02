"""The benchmark every method is scored on, and the score file every method writes.

Benchmark: the reconstructed candidates of DATA/view14.jsonl with an average gain of at least 0 dB, labels are signed
14-view PSNR gains in dB. Candidates below 0 dB are dropped for every method, and redundant views form class 0 in training
(src/data/gain_rules.py). Validation is cohorts I/J, test is K/L, training is every other sweep (DATA/split.json).
build_data.py creates both files.

Score file (<OUTPUT>/<method>/scores.pt): {"format", "rules", "validation": {"keys", "scores"}, "test": {"keys", "scores"}}.
Files without the current rules are refused, so results from before 2027-01-02 cannot enter a comparison by accident.
keys are the action keys (src.data.records.sample_key), scores is [runs, actions] and a larger score is a better
candidate. Any model that writes this file with save_scores can be compared, whatever branch it comes from.
"""
import json
import os
from pathlib import Path

import torch

from src.data.gain_rules import RULES, SEEDS, load_candidates, load_redundant  # SEEDS is used by the baselines
from src.data.records import sample_key, signed_gains
from src.data.splits import load_actions
from src.utils.file_io import atomic_save

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FASTGS_IJKL_DATA", ROOT / "data/fastgs-1900"))
OLD_OUTPUT = ROOT / "baselines/output"  # score files from before the rules
OUTPUT = OLD_OUTPUT / f"{RULES}-{DATA.name}"  # one folder per benchmark data, since models differ in training data
SPLITS = ("validation", "test")
FORMAT = "gain_scores_v1"


def split_indices(samples):
    """{"train", "validation", "test": action rows} by the cohort of each object."""
    split = json.loads((DATA / "split.json").read_text())
    held_out = {**dict.fromkeys(split["validation_sweeps"], "validation"), **dict.fromkeys(split["test_sweeps"], "test")}
    out = {"train": [], "validation": [], "test": []}
    for i, sample in enumerate(samples):
        out[held_out.get(split["sweep_by_object"][sample.scene_id], "train")].append(i)
    return out


def load_benchmark(drop_negative=True):
    """Reconstructed candidates, their rows per split, and their gains in dB. drop_negative=False only for other targets."""
    samples = (load_candidates if drop_negative else load_actions)(DATA / "view14.jsonl")
    return samples, split_indices(samples), signed_gains(samples)


def load_labelled():
    """What models train on: the candidates of load_benchmark, followed by the redundant views.

    Returns all samples, the rows per split with and without the redundant views, and the gains in dB."""
    samples = load_candidates(DATA / "view14.jsonl")
    count = len(samples)
    samples += load_redundant(DATA / "view14.jsonl")
    everything = split_indices(samples)
    return samples, everything, {k: [i for i in v if i < count] for k, v in everything.items()}, signed_gains(samples)


def candidate_cameras(samples):
    """Lattice index of the camera each candidate adds, from the renderer's results.json."""
    added, cameras = {}, []
    for sample in samples:
        source = sample.source_results
        if source not in added:
            runs = json.loads((DATA / source).read_text())["reconstructions"]
            base = set(runs["base"]["train_lattice_indices"])
            added[source] = {name: set(run["train_lattice_indices"]) - base for name, run in runs.items() if name != "base"}
        new = added[source][sample.candidate_id]
        if len(new) != 1:
            raise ValueError(f"{sample.scene_id}/{sample.experiment_id}/{sample.candidate_id} adds {len(new)} cameras.")
        cameras.append(next(iter(new)))
    return cameras


def save_scores(path, by_split, rules=RULES):
    """by_split: {split: (action keys, [runs, actions] or [actions] scores)}. rules=None for a model with other labels."""
    out = {"format": FORMAT, "rules": rules}
    for split, (keys, scores) in by_split.items():
        scores = torch.atleast_2d(torch.as_tensor(scores))
        if scores.shape[1] != len(keys) or len(set(keys)) != len(keys):
            raise ValueError(f"{split}: {len(keys)} keys do not match scores of shape {tuple(scores.shape)}.")
        out[split] = {"keys": list(keys), "scores": scores}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(out, path)


def save_action_scores(path, samples, indices, score, rules=RULES):
    """Write scores for all validation and test actions. score(rows) returns [actions] or [runs, actions]."""
    save_scores(path, {split: ([sample_key(samples[i]) for i in indices[split]], score(indices[split])) for split in SPLITS}, rules)
    print(f"Saved {path}", flush=True)


def load_scores(path, split, keys, rules=RULES):
    """[runs, actions] scores in the order of keys. Every action must have a finite score.

    rules=None reads files from before the rules, for the archived studies only."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file.")
    if rules is not None and saved.get("rules") != rules:
        raise ValueError(f"{path} was made under other label rules ({saved.get('rules')}), its numbers are not comparable. "
                         f"Retrain the model with the rules in src/data/gain_rules.py and save its scores again.")
    place = {key: j for j, key in enumerate(saved[split]["keys"])}
    missing = sum(key not in place for key in keys)
    if missing:
        raise ValueError(f"{path} has no score for {missing} of {len(keys)} {split} actions.")
    scores = saved[split]["scores"][:, [place[key] for key in keys]].numpy()
    if not torch.isfinite(torch.from_numpy(scores)).all():
        raise ValueError(f"{path} has nonfinite {split} scores.")
    return scores


def save_classes(path, samples, indices, classes):
    """Predicted class of every validation and test action, redundant views included, for classes.py.

    classes(rows) returns [runs, actions]."""
    atomic_save(dict(rules=RULES, **{split: dict(keys=[sample_key(samples[i]) for i in indices[split]],
                                                 classes=classes(indices[split])) for split in SPLITS}), path)
