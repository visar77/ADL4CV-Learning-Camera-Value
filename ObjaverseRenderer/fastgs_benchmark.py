"""Compare serial and pipelined reconstruction on an isolated six-object run."""

import csv
import math
import os
from pathlib import Path
import subprocess
from tempfile import mkdtemp
import time

import orchestrator
from evaluate_metrics import evaluation_fingerprint
from fastgs_pipeline import CpuScorer, CudaWorker
from sync_reconstruction import run_lock


def check_score_parity(root, objects):
    """Compare CPU scoring and in-memory rendering with the same legacy checkpoints."""
    fastgs_dir = orchestrator.TRAINING_CONFIG["fastgs_dir"]
    worker = CudaWorker(orchestrator.PYTHON, fastgs_dir)
    scorer = CpuScorer(fastgs_dir)
    tolerance = {"PSNR": 0.0001, "SSIM": 0.000001}
    differences = dict.fromkeys(tolerance, 0.0)
    compared = 0
    try:
        for object_id in objects:
            paths = sorted((root / "results" / object_id).glob("*/results.json"))
            if not paths:
                continue
            result = orchestrator.load_json(paths[0])
            views = Path(result["dataset_path"])
            test_hash = evaluation_fingerprint(views)
            references = None
            for name, record in result["reconstructions"].items():
                if record.get("evaluation_status") != "complete":
                    continue
                images, current_references = worker.request(
                    "render", Path(record["reconstruction_path"]), views,
                    Path(record["checkpoint_path"]), test_hash,
                )
                if current_references is not None:
                    references = current_references
                current = scorer.score(images, references)["per_view"]
                legacy = result["metrics"][name]["per_view"]
                if current.keys() != legacy.keys():
                    raise ValueError(f"Held-out view IDs differ for {paths[0]} / {name}")
                for view, scores in current.items():
                    for metric, value in scores.items():
                        previous = legacy[view][metric]
                        error = 0.0 if value == previous else abs(value - previous)
                        differences[metric] = max(differences[metric], error if math.isfinite(error) else math.inf)
                    compared += 1
            worker.close()
    finally:
        worker.close()
    return {
        "compared_views": compared,
        "max_absolute_difference": {
            metric: value if math.isfinite(value) else None for metric, value in differences.items()
        },
        "passed": bool(compared) and all(differences[name] <= limit for name, limit in tolerance.items()),
    }


def benchmark_sweep(mode, manifest):
    if mode not in ("serial", "pipelined") or not manifest.get("experiments_by_object"):
        raise ValueError("Benchmark requires a prepared sweep and mode serial or pipelined.")
    objects = manifest["objects"][:6]
    if len(objects) != 6:
        raise ValueError("Benchmark requires six prepared objects.")
    os.environ["FASTGS_PIPELINED"] = "1" if mode == "pipelined" else "0"
    production = orchestrator.CONFIG["run_root"]
    root = Path(mkdtemp(prefix=f"{production.name}-benchmark-{mode}-", dir=production.parent))
    orchestrator.CONFIG.update(
        run_root=root, views_root=root / "views", results_root=root / "results",
        reconstructions_root=root / "reconstructions",
    )
    assets = orchestrator.load_json(orchestrator.CONFIG["objects_manifest"])["objects"]
    source_ids = {asset["object_id"]: asset["source_id"] for asset in assets}
    assignments = {name: manifest["experiments_by_object"][name] for name in objects}
    configs = {**manifest["configs"], "ObjaverseRenderer/orchestrator_config.json": orchestrator.config_snapshot()}
    orchestrator.save_json(root / "run_manifest.json", {
        **manifest,
        "objects": objects,
        "source_ids": [source_ids[name] for name in objects],
        "experiments_by_object": assignments,
        "configs": configs,
    })
    print(f"Benchmark {mode}: {root}", flush=True)

    command = [
        "nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used",
        "--format=csv,noheader,nounits", "--loop=1",
    ]
    if os.environ.get("SLURM_JOB_GPUS"):
        command.extend(["--id", os.environ["SLURM_JOB_GPUS"]])
    samples_path = root / "gpu.csv"
    with run_lock(root), samples_path.open("w") as samples:
        monitor = subprocess.Popen(command, stdout=samples)
        try:
            started = time.monotonic()
            waits = orchestrator.main(["--use-candidate-base", "--skip-failed-object"], object_ids=objects)
            elapsed = time.monotonic() - started
        finally:
            monitor.terminate()
            monitor.wait()

    scored = 0
    for path in (root / "results").glob("*/*/results.json"):
        result = orchestrator.load_json(path)
        completed = sum(
            item.get("evaluation_status") == "complete"
            for item in result["reconstructions"].values()
        )
        scored += completed == 11
    with samples_path.open() as samples:
        values = [(int(row[2]), int(row[3])) for row in csv.reader(samples) if len(row) == 4]
    if not values:
        raise RuntimeError(f"No valid GPU samples logged in {samples_path}")
    summary = {
        "mode": mode,
        "planned_experiments": sum(map(len, assignments.values())),
        "scored_experiments": scored,
        "seconds": elapsed,
        "scored_experiments_per_gpu_hour": scored * 3600 / elapsed,
        "zero_utilization_fraction": sum(util == 0 for util, _ in values) / len(values),
        "mean_gpu_utilization_percent": sum(util for util, _ in values) / len(values),
        "peak_gpu_memory_mib": max(memory for _, memory in values),
        **(waits or {}),
    }
    if mode == "serial" and scored == summary["planned_experiments"]:
        summary["score_parity"] = check_score_parity(root, objects)
    orchestrator.save_json(root / "benchmark_summary.json", summary)
    print(summary, flush=True)
