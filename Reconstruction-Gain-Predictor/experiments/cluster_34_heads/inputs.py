"""Verify the imported labels and materialize the cached inputs for this study."""
from collections import Counter
from dataclasses import replace
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from gain_predictor.artifacts import file_sha256, image_hashes, relative_path
from gain_predictor.data.manifest import load_manifest
from gain_predictor.data.records import sample_key, target_values
from gain_predictor.feature_cache import FeatureStore, feature_identity
from refinement_models import context_inputs
from run import make_matrices


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ROOT = PROJECT.parent
IMPORT = PROJECT / "data/cluster_34"
DISTRIBUTIONS = ROOT / "ObjaverseRenderer/experiments/metric_distributions"
CLUSTER = ROOT / "cluster_34"


def prepare(output):
    manifest = IMPORT / "complete-34-psnr.jsonl"
    cache_path = IMPORT / "lvsm/features.pt"
    actions_path = DISTRIBUTIONS / "output_cluster_34/actions.csv"
    with actions_path.open(newline="") as stream:
        actions = list(csv.DictReader(stream))
    # This export includes three PSNR aliases that the local loader predates.
    # Rebase the paths in an ephemeral manifest, retaining all camera metadata.
    with TemporaryDirectory() as temporary:
        local_manifest = Path(temporary) / "local.jsonl"
        with manifest.open() as source, local_manifest.open("w") as destination:
            for line in source:
                record = json.loads(line)
                if (record.pop("metric") != "PSNR"
                        or record.pop("base_metric") != record["base_psnr"]
                        or record.pop("candidate_metric") != record["candidate_psnr"]):
                    raise ValueError("The exported PSNR aliases do not match their canonical labels.")
                record["context_image_paths"] = [
                    str(CLUSTER / Path(path).relative_to("../../../"))
                    for path in record["context_image_paths"]
                ]
                record["source_results"] = str(CLUSTER / Path(record["source_results"]).relative_to("../../../"))
                destination.write(json.dumps(record) + "\n")
        rebased = load_manifest(local_manifest)
    by_key = {sample_key(s): s for s in rebased if s.label_kind == "retrained"}
    if len(rebased) != 4080 or len(by_key) != 3400 or len(actions) != 3400:
        raise ValueError("Unexpected record counts for the 34-object signed-gain study.")
    store = FeatureStore(cache_path)
    hashes = image_hashes(rebased)
    identities = [feature_identity(s, hashes) for s in rebased]
    if set(identities) != store.bundle["features"].keys():
        raise ValueError("The feature cache and rebased manifest disagree on image/camera identities.")
    keys = dict(zip(map(sample_key, rebased), identities, strict=True))
    samples, features, audit_rows = [], {}, []
    observed_sources = set()
    for row in actions:
        scene, exp = row["object"], row["experiment"]
        source_ids = ["\x1f".join((scene, exp, name)) for name in json.loads(row["candidate_names"])]
        observed_sources.update(source_ids)
        matches = [by_key[key] for key in source_ids]
        base = float(row["base_PSNR"])
        candidate = float(row["PSNR"])
        if any(s.base_psnr != base for s in matches):
            raise ValueError(f"Base label differs between manifest and results: {source_ids}")
        if abs(sum(s.candidate_psnr for s in matches) / len(matches) - candidate) > 1e-9:
            raise ValueError(f"Candidate label differs between manifest and results: {source_ids}")
        if len({keys[k] for k in source_ids}) != 1:
            raise ValueError(f"Equivalent physical camera actions have different cache identities: {source_ids}")
        key = keys[source_ids[0]]
        gain = float(row["gain_PSNR"])
        sample = replace(matches[0], candidate_psnr=candidate, psnr_gain=gain / abs(base),
                         label_sources=tuple(source_ids),
                         observed_gains=tuple(s.psnr_gain for s in matches))
        features[len(samples)] = store.bundle["features"][key].float()
        samples.append(sample)
        audit_rows.append({"scene": scene, "experiment": exp, "candidate": sample.candidate_id,
                           "candidate_index": int(row["candidate_index"]), "source_ids": source_ids,
                           "base_views": int(row["base_views"]), "base_psnr": base, "gain_db": gain,
                           "train_indices": json.loads(row["train_indices"])})
    if observed_sources != by_key.keys() or len(features) != len({keys[sample_key(s)] for s in samples}):
        raise ValueError("The source-label join lost or repeated a physical training action.")

    matrices, width = make_matrices(samples, features)
    if not all(torch.isfinite(matrix).all() for matrix in matrices.values()):
        raise ValueError("The training matrices must be finite.")
    context, encoded = context_inputs(samples, hashes, cache_path.parent / store.identity / "contexts")
    contexts = {(s.scene_id, s.experiment_id) for s in samples}
    if encoded != len(contexts):
        raise ValueError("Expected exactly one verified LVSM encoder state per context.")
    with (DISTRIBUTIONS / "output/actions.csv").open(newline="") as stream:
        historical = sorted({row["object"] for row in csv.DictReader(stream)} - {"Dinavac DV-19"})
    # Context block is geometry followed by encoder embedding. Candidate residual
    # excludes the log view count, which is included in the context block.
    residual = (torch.cat(context, dim=1),
                torch.cat((matrices["geometry_ridge"][:, 1:], matrices["lvsm_ridge"]), dim=1))
    data_audit = {
        "input_paths": {name: relative_path(path, output) for name, path in
                        (("manifest", manifest), ("cache", cache_path), ("actions", actions_path))},
        "input_sha256": {name: file_sha256(path) for name, path in
                         (("manifest", manifest), ("cache", cache_path), ("actions", actions_path))},
        "retrained_records": len(by_key), "excluded_redundancy_controls": len(rebased) - len(by_key),
        "physical_actions": len(samples), "contexts": len(contexts), "archived_cohort_scene_ids": historical,
        "scenes": dict(sorted(Counter(s.scene_id for s in samples).items())),
        "unique_cache_identities": len(set(identities)),
        "checked_source_images": len(hashes), "cached_encoder_contexts": encoded, "embedding_dim": width,
        "cache_spec": store.spec, "target": "candidate PSNR minus base PSNR in dB",
        "torch": str(torch.__version__),
    }
    (output / "data_audit.json").write_text(json.dumps(data_audit, indent=2, allow_nan=False) + "\n")
    return audit_rows, matrices, residual, target_values(samples, "delta-db").flatten(), width, historical


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.save(prepare(args.output), args.output / ".verified_inputs.pt")
