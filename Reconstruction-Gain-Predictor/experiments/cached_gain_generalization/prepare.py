"""Join the imported embeddings to locally scored physical camera actions."""
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import torch

from gain_predictor.artifacts import file_sha256, image_hashes, relative_path
from gain_predictor.data.manifest import build_manifest, load_manifest
from gain_predictor.data.records import deduplicate_samples, sample_key, target_values
from gain_predictor.feature_cache import FeatureStore, feature_identity


PROJECT = Path(__file__).resolve().parents[2]
RENDERER = PROJECT.parent / "ObjaverseRenderer" / "data"
IMPORT = PROJECT / "data" / "processed" / "all_ten.jsonl"
FEATURES = PROJECT / "data" / "features" / "all_ten_lvsm512" / "features.pt"
SMALL = ("Crate", "Emo dream pony", "Goldman BEAR", "HW 9")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def physical_key(sample, cameras):
    base, candidate = cameras[sample_key(sample)]
    return sample.scene_id, tuple(sorted(base)), candidate


def index_results(output):
    paths = []
    cameras = {}
    inventory = defaultdict(Counter)
    evaluator_hashes = Counter()
    for path in sorted((RENDERER / "results").glob("*/*/results.json")):
        result = json.loads(path.read_text())
        scene, experiment = result["object_id"], result["experiment_id"]
        inventory[scene]["result_files"] += 1
        metrics = result.get("metrics", {})
        if "PSNR" not in metrics.get("base", {}).get("averages", {}):
            inventory[scene]["unscored_bases"] += 1
            continue
        paths.append(path)
        inventory[scene]["scored_bases"] += 1
        records = result["reconstructions"]
        base = tuple(records["base"]["train_lattice_indices"])
        provenance = result["metrics_provenance"]
        iterations = result["metrics_iterations"]
        assert records["base"]["status"] == "complete" and iterations["base"] == 30000
        for name, entry in records.items():
            if name == "base" or "PSNR" not in metrics.get(name, {}).get("averages", {}):
                continue
            if entry["status"] == "redundant":
                inventory[scene]["redundancy_aliases"] += 1
                continue
            assert entry["status"] == "complete" and entry["iterations"] == iterations[name] == 3000
            for field in ("test_data_sha256", "evaluator_sha256"):
                assert provenance[name][field] == provenance["base"][field], (path, name, field)
            evaluator_hashes[provenance[name]["evaluator_sha256"]] += 1
            indices = entry["train_lattice_indices"]
            added = set(indices) - set(base)
            assert set(base) < set(indices) and len(added) == 1 and len(indices) == len(base) + 1
            inventory[scene]["scored_observations"] += 1
            cameras["\x1f".join((scene, experiment, name))] = (base, added.pop())

    with TemporaryDirectory() as temp:
        staging = Path(temp) / "results"
        for path in paths:
            link = staging.joinpath(*path.parts[-3:])
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(path)
        raw = build_manifest(staging, RENDERER / "views", output / "renderer_manifest.jsonl",
                             duplicates="keep")
    captured = [sample for sample in raw if sample.label_kind == "retrained"]
    assert set(cameras) == {sample_key(sample) for sample in captured}
    physical = deduplicate_samples(captured)
    assert len(physical) == len({physical_key(s, cameras) for s in captured})
    for scene, counts in inventory.items():
        rows = [sample for sample in physical if sample.scene_id == scene]
        counts["physical_actions"] = len(rows)
        counts["negative_actions"] = int((target_values(rows, "delta-db") < 0).sum())
    return physical, cameras, inventory, evaluator_hashes


def join_cache(samples, cameras, output, inventory):
    imported = load_manifest(IMPORT)
    # Rebase only imported image locations. Local renderer output supplies the labels.
    imported = [
        replace(sample, context_image_paths=tuple(
            str(RENDERER / "views" / Path(path).relative_to("../../../ObjaverseRenderer/views"))
            for path in sample.context_image_paths
        ))
        for sample in imported
    ]
    store = FeatureStore(FEATURES)
    store.matrix(imported)  # Check all imported entries, including excluded controls.
    hashes = image_hashes(samples)
    ids = [feature_identity(sample, hashes) for sample in samples]
    cache = store.bundle["features"]
    supported = {i: cache[key].float() for i, key in enumerate(ids) if key in cache}
    imported_capture = [sample for sample in imported if sample.label_kind == "retrained"]
    local_by_key = {physical_key(samples[i], cameras): i for i in supported}
    joined = set()
    for sample in imported_capture:
        local = local_by_key[physical_key(sample, cameras)]
        row = samples[local]
        assert sample.base_psnr == row.base_psnr and sample.candidate_psnr == row.candidate_psnr
        assert sample.label_sources == row.label_sources
        joined.add(local)
    assert joined == set(supported) and len(imported_capture) == len(supported)
    assert len(set(ids[i] for i in supported)) == len(supported)
    for scene, counts in inventory.items():
        counts["cached_physical_actions"] = sum(samples[i].scene_id == scene for i in supported)

    serialized = []
    for sample in samples:
        row = replace(sample, path_root=output,
                      context_image_paths=tuple(relative_path(p, output) for p in sample.image_paths),
                      source_results=relative_path(sample.path_root / sample.source_results, output))
        serialized.append(json.dumps(row.to_json()))
    (output / "actions.jsonl").write_text("\n".join(serialized) + "\n")
    return supported, {
        "manifest": relative_path(IMPORT, output),
        "manifest_sha256": file_sha256(IMPORT),
        "bundle": relative_path(FEATURES, output),
        "bundle_sha256": file_sha256(FEATURES),
        "spec": store.spec,
        "verified_cache_records": len(imported),
        "excluded_redundancy_controls": len(imported) - len(imported_capture),
        "verified_local_action_labels": len(supported),
        "cached_scenes": sorted({samples[i].scene_id for i in supported}),
        "embedding_width": next(iter(supported.values())).numel(),
    }


def prepare(output):
    samples, cameras, inventory, evaluators = index_results(output)
    embeddings, cache_audit = join_cache(samples, cameras, output, inventory)
    metadata = {
        "cache": cache_audit,
        "renderer_scenes": dict(sorted(inventory.items())),
        "views_without_result_files": sorted(p.name for p in (RENDERER / "views").iterdir()
                                             if p.is_dir() and p.name not in inventory),
        "recorded_evaluator_hash_counts": dict(evaluators),
        "target": "candidate PSNR minus base PSNR in dB",
        "versions": {"torch": str(torch.__version__)},
    }
    write_json(output / "data_audit.json", metadata)
    return samples, cameras, embeddings
