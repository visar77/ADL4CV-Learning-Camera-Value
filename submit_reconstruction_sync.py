"""Submit a FastGS reconstruction and its dependent CPU export."""

import argparse
import getpass
import hashlib
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TERMINAL_STATES = {
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
}


def sbatch(*args):
    result = subprocess.check_output(["sbatch", "--parsable", *args], cwd=ROOT, text=True).strip()
    job_id = result.partition(";")[0]
    if not job_id.isdecimal():
        raise RuntimeError(f"Unexpected sbatch response: {result!r}")
    return job_id


def submit(args, config, exclusive_lock):
    run_root = config["run_root"]
    if args.object_id is not None:
        from reconstruct_single_object import pilot_config, prepare_pilot

        run_root = run_root / ".fastgs-sync" / "pilots" / args.dataset_id
        output = pilot_config(run_root)
        gpu_args = ["--pilot", str(run_root)]
    else:
        output = config
        gpu_args = ["--sync-roots", *(str(config[key]) for key in ("run_root", "views_root", "results_root"))]
    state = run_root / ".fastgs-sync"
    export = state / args.dataset_id
    key = hashlib.sha256(str(run_root).encode()).hexdigest()[:16]
    gpu_name = f"fastgs-batch-{key}"
    sync_name = f"fastgs-sync-{key}"

    with exclusive_lock(state / "submit.lock"):
        queued = subprocess.check_output(
            ["squeue", "--noheader", "--states=all", "--format=%i|%j|%T", f"--user={getpass.getuser()}"],
            text=True,
        )
        active = []
        for line in queued.splitlines():
            job, name, status = line.split("|", 2)
            if name in (gpu_name, sync_name) and status.strip() not in TERMINAL_STATES:
                active.append(job.strip())
        if active:
            raise RuntimeError(f"{run_root} already has an active reconstruction or export ({', '.join(active)}).")
        if args.object_id is not None:
            prepare_pilot(run_root, config["objects_root"], args.object_id, args.experiment_id)
        (ROOT / "logs").mkdir(exist_ok=True)
        gpu_job = sbatch("--export=ALL", f"--job-name={gpu_name}", "reconstruct.sbatch", *gpu_args)
        action = "stage" if args.stage_only else "sync"
        worker_args = [
            action, "--run-root", str(run_root), "--views-root", str(output["views_root"]),
            "--results-root", str(output["results_root"]),
            "--staging-dir", str(export), "--dataset-id", args.dataset_id, "--job-id", gpu_job,
        ]
        if not args.stage_only:
            worker_args.extend(["--repo", args.repo])
        print(f"GPU job {gpu_job} submitted for {run_root}", flush=True)
        try:
            cpu_job = sbatch("--export=ALL", f"--partition={args.cpu_partition}", f"--job-name={sync_name}",
                             f"--dependency=afterany:{gpu_job}", "sync_reconstruction.sbatch", *worker_args)
        except (OSError, subprocess.SubprocessError, RuntimeError) as error:
            raise RuntimeError(f"CPU export submission failed. GPU job {gpu_job} is still submitted. "
                               f"Its output can be staged separately after completion. {error}") from error
        print(f"CPU {action} job {cpu_job} submitted after GPU job {gpu_job}; staging at {export}")


def main(argv=None):
    sys.path.insert(0, str(ROOT / "ObjaverseRenderer"))
    import orchestrator
    from sync_reconstruction import dataset_id, exclusive_lock

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-partition", required=True, help="Approved CPU partition with access to the run root")
    parser.add_argument("--dataset-id", required=True, help="Stable ID for this run in the dataset repository")
    parser.add_argument("--repo", help="Private Hugging Face dataset repository (ORG/NAME)")
    parser.add_argument("--stage-only", action="store_true", help="Leave archives ready for an offline-node transfer")
    parser.add_argument("--object-id", help="Run a pilot using this GLB filename stem")
    parser.add_argument("--experiment-id", help="Limit the pilot to one experiment (default: all experiments)")
    args = parser.parse_args(argv)
    if not args.stage_only and not args.repo:
        parser.error("--repo is required for upload; use --stage-only for a CPU node without outbound access")
    if args.repo and not re.fullmatch(r"[^/\s]+/[^/\s]+", args.repo):
        parser.error("--repo must be ORG/NAME")
    if args.object_id is None and args.experiment_id is not None:
        parser.error("--experiment-id requires --object-id")
    if args.dataset_id.startswith("pilot-"):
        parser.error("Use an unprefixed dataset ID. The pilot- prefix is assigned to single-object runs.")
    try:
        if args.object_id is not None:
            args.dataset_id = f"pilot-{args.dataset_id}"
        dataset_id(args.dataset_id)
        if args.object_id is None:
            orchestrator.check_prepared_run()
        submit(args, orchestrator.CONFIG, exclusive_lock)
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as error:
        print(f"Submission failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
