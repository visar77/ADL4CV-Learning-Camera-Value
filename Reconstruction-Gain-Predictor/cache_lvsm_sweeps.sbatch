#!/usr/bin/env bash
#SBATCH --job-name=lvsm-sweeps
#SBATCH --partition=rtx_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
repo="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
cluster_env="$HOME/miniforge3/envs/adl4cv-learning"
python="$cluster_env/bin/python"
scratch="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
output="$scratch/fastgs-lvsm-all"
manifest="$output/all-psnr.jsonl"
predictor="$repo/Reconstruction-Gain-Predictor"
export LD_LIBRARY_PATH="$cluster_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

mkdir -p "$output"
exec 9>"$output/.cache.lock"
if ! flock -n 9; then
    echo "An LVSM extraction already uses $output." >&2
    exit 1
fi

weights="$predictor/lvsm_scene_encoder_decoder_res512.pt"
if [[ ! -s "$weights" ]]; then
    weights="$predictor/data/weights/lvsm_scene_encoder_decoder_res512.pt"
fi

cd "$predictor"
"$python" -B -u - "$repo" "$scratch" "$output" <<'PY'
from pathlib import Path
import sys
from tempfile import mkdtemp

repo, scratch, output = (Path(arg).resolve() for arg in sys.argv[1:])
sys.path.insert(0, str(repo / "ObjaverseRenderer"))
from evaluate_metrics import evaluation_fingerprint
from gain_predictor.data.manifest import build_manifest
from sync_reconstruction import collect_results, collect_views, read_json, run_lock

sweeps = (
    "fastgs-100-objects",
    "fastgs-20-original-80-new",
    "fastgs-new100-a-20261205",
    "fastgs-new100-b-20261205",
    "fastgs-new100-c-20261206",
    "fastgs-new100-d-20261206",
)
runs = [scratch / name for name in sweeps]
for run in runs:
    if not (run / "run_manifest.json").is_file():
        raise SystemExit(f"Missing prepared sweep: {run}")

snapshot = Path(mkdtemp(prefix="inputs-", dir=output))
views_root, results_root = snapshot / "views", snapshot / "results"
views_root.mkdir()
object_ids = []
seen = set()
for run in runs:
    scored_objects = scored_contexts = 0
    with run_lock(run):
        prepared = read_json(run / "run_manifest.json")
        for object_id, experiments in prepared["experiments_by_object"].items():
            if object_id.casefold() in seen:
                raise SystemExit(f"Object name occurs in more than one sweep: {object_id}")
            seen.add(object_id.casefold())
            view_dir = run / "views" / object_id
            try:
                _, train_count = collect_views(view_dir)
                test_hash = evaluation_fingerprint(view_dir)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                print(f"Skipping {run.name}/{object_id}: {error}")
                continue
            scores = collect_results(run / "results" / object_id, object_id,
                                     train_count, test_hash, experiments)
            if not scores:
                continue
            (views_root / object_id).symlink_to(view_dir, target_is_directory=True)
            for name, receipt in scores.items():
                target = results_root / object_id / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(receipt)
            object_ids.append(object_id)
            scored_objects += 1
            scored_contexts += len(scores)
    if not scored_objects:
        raise SystemExit(f"No usable score receipts found in {run}")
    planned_contexts = sum(map(len, prepared["experiments_by_object"].values()))
    print(f"{run.name}: {scored_objects}/{len(prepared['objects'])} objects, "
          f"{scored_contexts}/{planned_contexts} scored contexts")

samples = build_manifest(results_root, views_root, snapshot / "all-psnr.jsonl",
                         metric="PSNR", object_ids=object_ids)
for name in ("all-psnr.audit.json", "all-psnr.jsonl"):
    link = output / f".{name}.tmp"
    link.unlink(missing_ok=True)
    link.symlink_to(Path(snapshot.name) / name)
    link.replace(output / name)
print(f"Prepared {len(samples)} PSNR records in {output / 'all-psnr.jsonl'}")
PY

exec "$python" -B -u cache_features.py \
    --dataset "$manifest" --output "$output/lvsm512-bf16" --lvsm-checkpoint "$weights" \
    --image-size 512 --lvsm-latent-tokens 3072 --device cuda --precision bf16 --candidate-batch-size 1
