"""Repeat sweep experiments to compare full and base-initialized reconstructions.

Every repetition of an object/experiment pair trains, on the same images and cameras:

    base                 the base views from scratch, 30k iterations
    <candidate>          base views + candidate, 3k iterations from this base (the sweep protocol)
    full-<candidate>     base views + candidate from scratch, 30k iterations

Base views, candidates, training and scoring come from orchestrator.py, so they
match the production sweeps. Repetitions use the same commands and the same fixed
FastGS seed; they differ only through nondeterministic GPU arithmetic.

    FASTGS_SWEEP=full-vs-base-variability python full_vs_base_variability.py run
    python full_vs_base_variability.py report --run-root RUN_ROOT

Finished reconstructions are kept, so ``run`` resumes. Repetitions 1 and 2 of all
objects come before repetition 3, so a run that stops early still has repeats.
Results: RUN_ROOT/repetitions/<n>/results/<object>/<experiment>/results.json
"""

import argparse
import csv
from functools import partial
from itertools import permutations
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

RENDERER_ROOT = Path(__file__).resolve().parents[1]
FULL = "full-"
TIER_CUTOFFS = (0.0, 0.25, 0.5, 1.0, 2.0)  # Tier 0: gain <= 0. As FIXED_CUTOFFS in the predictor.
FACE_RESERVE_SECONDS = 600


# ---------------------------------------------------------------- reconstruction

def cell_done(path, names):
    if not path.is_file():
        return False
    result = json.loads(path.read_text(encoding="utf-8"))
    return all(
        result["reconstructions"].get(name, {}).get("status") == "complete"
        and name in result.get("metrics", {})
        for name in names
    )


def run(args):
    sys.path.insert(0, str(RENDERER_ROOT))
    import orchestrator
    from fastgs_pipeline import CPU_RENDER_THREADS, FastGSPipeline
    from object_skips import ObjectSkips
    from sync_reconstruction import run_lock

    manifest = orchestrator.check_prepared_run()
    config = orchestrator.CONFIG
    run_root = config["run_root"]
    if config["base_cloud_ply"] is not None:
        raise SystemExit("base_cloud_ply must be null: every repetition trains its own base.")
    if args.smoke_test:
        orchestrator.TRAINING_CONFIG.update(
            base_iterations=1000, candidate_iterations=1000, candidate_base_iterations=1500)
    objects = args.object_id or manifest["objects"]
    unknown = set(objects) - set(manifest["objects"])
    if unknown:
        raise SystemExit(f"Objects outside the prepared run: {sorted(unknown)}")
    experiments = orchestrator.load_experiments()
    selected = args.experiment_id or [item["id"] for item in experiments]
    repetitions = range(1, args.repetitions + 1)
    passes = [rounds for rounds in (repetitions[:2], repetitions[2:]) if rounds]

    short_args = orchestrator.build_parser().parse_args(["--use-candidate-base", "--continue-on-error"])
    full_args = orchestrator.build_parser().parse_args(["--continue-on-error"])
    modes = orchestrator.prepared_render_modes(run_root)
    views = partial(orchestrator.ensure_views, rerender=False, normalize_scene=modes[0],
                    bounding_box_init=modes[1], cpu_threads=CPU_RENDER_THREADS)

    # Record pure training times without touching the sweep code.
    train = orchestrator.run_training
    timing_path = run_root / "timings.jsonl"

    def timed_training(object_dir, model_dir, indices, iterations, init_ply, retrain, **options):
        reused = orchestrator.checkpoint_path(model_dir, iterations).is_file()
        started = time.monotonic()
        checkpoint = train(object_dir, model_dir, indices, iterations, init_ply, retrain, **options)
        if not reused:
            kind = "short" if init_ply else "base" if model_dir.name == "base" else "full"
            with timing_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps({"kind": kind, "seconds": time.monotonic() - started,
                                       "model": str(model_dir.relative_to(run_root))}) + "\n")
        return checkpoint

    orchestrator.run_training = timed_training

    def use_repetition(repetition):
        folder = run_root / "repetitions" / str(repetition)
        config["results_root"] = folder / "results"
        config["reconstructions_root"] = folder / "reconstructions"
        return folder

    def score_faces(object_id, rounds):
        """Add the six cube-face views, which complete the 14 test views."""
        commands = [["render_face_views.py", "--threads", str(os.cpu_count() if args.threads is None else args.threads)]]
        for repetition in rounds:
            folder = use_repetition(repetition)
            if (config["results_root"] / object_id).is_dir():
                commands.append(["score_face_views.py", "--results-root", str(folder / "results"),
                                 "--reconstructions-root", str(folder / "reconstructions")])
        ok = True
        for script, *options in commands:
            # This process already holds the run lock.
            ok &= subprocess.run([sys.executable, "-B", "-u", str(RENDERER_ROOT / script), "--run-root", str(run_root),
                                  "--object-id", object_id, "--no-lock", *options]).returncode == 0
        return ok

    failed, longest, stopped = False, 0.0, False
    with run_lock(run_root):
        skips = ObjectSkips(run_root, short_args, orchestrator.load_json, orchestrator.save_json)
        evaluator = RENDERER_ROOT / "evaluate_metrics.py"
        with FastGSPipeline(orchestrator.PYTHON, orchestrator.TRAINING_CONFIG["fastgs_dir"], evaluator,
                            orchestrator.save_json, skips, short_args) as pipeline:
            def drain():
                while pipeline.pending:
                    pipeline.finish_score()

            for rounds in passes:
                for object_id, get_views in pipeline.prefetch_views(objects, views):
                    object_dir, global_train = get_views()
                    pipeline.start_object(object_dir, global_train)
                    plans = orchestrator.plan_candidates(object_id, object_dir, global_train, experiments)
                    for experiment_id in selected:
                        base, candidates = plans[experiment_id]
                        # Redundancy controls copy the base and need no training.
                        short = [item for item in candidates if item["status"] != "redundant"]
                        if args.smoke_test:
                            short = short[:3]
                        full = [{**item, "id": FULL + item["id"]} for item in short]
                        names = ["base", *(item["id"] for item in short + full)]
                        for repetition in rounds:
                            use_repetition(repetition)
                            path = config["results_root"] / object_id / experiment_id / "results.json"
                            if cell_done(path, names):
                                continue
                            if args.deadline and time.time() + 1.2 * longest + FACE_RESERVE_SECONDS > args.deadline:
                                stopped = True
                                break
                            started = time.monotonic()
                            print(f"=== {object_id} / {experiment_id} / repetition {repetition} "
                                  f"({time.strftime('%F %T')})", flush=True)
                            # Both calls write the same results.json, so finish all scores in between.
                            for jobs, options in ((short, short_args), (full, full_args)):
                                try:
                                    orchestrator.run_experiment(object_id, object_dir, experiment_id, base, jobs,
                                                                options, pipeline=pipeline)
                                finally:
                                    drain()
                            longest = max(longest, time.monotonic() - started)
                            if not cell_done(path, names):
                                print(f"Incomplete: {path}", file=sys.stderr, flush=True)
                                failed = True
                        if stopped:
                            break
                    pipeline.worker.close()  # Free its GPU memory for the face scorer.
                    failed |= not score_faces(object_id, rounds)
                    if stopped:
                        break
                if stopped:
                    break
    if stopped:
        print("Time limit close: stopped early. Submit again to continue.", flush=True)
    report(argparse.Namespace(run_root=run_root, output=None))
    return 1 if failed else 0


# ---------------------------------------------------------------- analysis

def load_cells(run_root):
    """{(object, experiment): {"ids", "repetitions", "base": [R], "short": [R, C], "full": [R, C]}} per metric, complete repetitions only."""
    found = {}
    for path in sorted((run_root / "repetitions").glob("*/results/*/*/results.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        scores = result.get("metrics_14view", {})
        ids = [name for name in result["reconstructions"] if name != "base" and not name.startswith(FULL)]
        names = ["base", *ids, *(FULL + name for name in ids)]
        if not ids or any(name not in scores for name in names):
            continue
        cameras = {name: result["reconstructions"][name]["train_lattice_indices"] for name in ids}
        for name, cams in cameras.items():
            if result["reconstructions"][FULL + name]["train_lattice_indices"] != cams:
                raise ValueError(f"Cameras differ between the protocols: {path} {name}")
        found.setdefault((result["object_id"], result["experiment_id"]), []).append((cameras, scores, int(path.parents[3].name)))
    cells = {"PSNR": {}, "SSIM": {}}
    for key, runs in found.items():
        if any(cameras != runs[0][0] for cameras, _, _ in runs):
            raise ValueError(f"Cameras differ between the repetitions of {key}")
        ids = list(runs[0][0])
        for metric, out in cells.items():
            value = lambda scores, name: scores[name]["averages"][metric]
            out[key] = {
                "ids": ids,
                "repetitions": [number for _, _, number in runs],
                "base": np.array([value(scores, "base") for _, scores, _ in runs]),
                "short": np.array([[value(scores, name) for name in ids] for _, scores, _ in runs]),
                "full": np.array([[value(scores, FULL + name) for name in ids] for _, scores, _ in runs]),
            }
    return cells


def quantities(cell):
    return {
        "base PSNR": cell["base"][:, None],
        "base-init PSNR": cell["short"],
        "full PSNR": cell["full"],
        "base-init gain": cell["short"] - cell["base"][:, None],
        "full gain": cell["full"] - cell["base"][:, None],
    }


def spread(cells):
    """Run-to-run standard deviations of each quantity, over cells with at least two repetitions."""
    rows = {}
    for cell in cells:
        if len(cell["base"]) < 2:
            continue
        for name, values in quantities(cell).items():
            rows.setdefault(name, []).append((values.std(axis=0, ddof=1), np.ptp(values, axis=0), len(values) - 1))
    out = {}
    for name, items in rows.items():
        deviations = np.concatenate([item[0] for item in items])
        weights = np.concatenate([np.full(len(item[0]), item[2]) for item in items])
        out[name] = {
            "n": len(deviations),
            "pooled_sd": float(np.sqrt(np.average(deviations**2, weights=weights))),
            "median_sd": float(np.median(deviations)),
            "p95_sd": float(np.percentile(deviations, 95)),
            "max_range": float(np.concatenate([item[1] for item in items]).max()),
        }
    return out


def ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    scale = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / scale) if scale > 0 else float("nan")


def agreement(cells, first, second, same_repetition=False):
    """Compare the gains of two protocols. Different repetitions share no base, hence no common noise."""
    xs, ys, within, top, tiers = [], [], [], [], []
    for cell in cells:
        gains = {"short": cell["short"] - cell["base"][:, None], "full": cell["full"] - cell["base"][:, None]}
        count = len(cell["base"])
        pairs = [(i, i) for i in range(count)] if same_repetition else list(permutations(range(count), 2))
        for i, j in pairs:
            x, y = gains[first][i], gains[second][j]
            xs.append(x)
            ys.append(y)
            if len(x) > 2:
                within.append(correlation(ranks(x), ranks(y)))
            top.append(x.argmax() == y.argmax())
            tiers.append(np.mean(np.digitize(x, TIER_CUTOFFS, right=True) == np.digitize(y, TIER_CUTOFFS, right=True)))
    if not xs:
        return None
    x, y = np.concatenate(xs), np.concatenate(ys)
    return {
        "pearson": correlation(x, y),
        "spearman": correlation(ranks(x), ranks(y)),
        "spearman_within_view_set": float(np.nanmean(within)) if within else float("nan"),
        "same_best_candidate": float(np.mean(top)),
        "same_tier": float(np.mean(tiers)),
        "mean_abs_difference": float(np.abs(x - y).mean()),
        "mean_difference": float((x - y).mean()),
    }


def choice_value(cells):
    """Mean full gain, measured in a separate repetition, of the candidate that each protocol would pick."""
    picked = {"base-init": [], "full": [], "random": []}
    for cell in cells:
        short, full = (cell[name] - cell["base"][:, None] for name in ("short", "full"))
        for i, j in permutations(range(len(cell["base"])), 2):
            picked["base-init"].append(full[j][short[i].argmax()])
            picked["full"].append(full[j][full[i].argmax()])
            picked["random"].append(full[j].mean())
    return {name: float(np.mean(values)) for name, values in picked.items()} if picked["full"] else None


COMPARISONS = (
    ("full vs full, other repetition", ("full", "full", False)),
    ("base-init vs base-init, other repetition", ("short", "short", False)),
    ("base-init vs full, other repetition", ("short", "full", False)),
    ("base-init vs full, same base", ("short", "full", True)),
)


def summarize(cells):
    return {
        "view_sets": len(cells),
        "spread": spread(cells),
        "agreement": {name: agreement(cells, *options) for name, options in COMPARISONS},
        "choice": choice_value(cells),
    }


def report(args):
    run_root = args.run_root.expanduser().resolve()
    output = (args.output or run_root / "report").expanduser().resolve()
    cells = load_cells(run_root)
    psnr = cells["PSNR"]
    if not psnr:
        raise SystemExit(f"No complete repetition with 14-view scores under {run_root}")
    groups = {"all": list(psnr.values())}
    for position, label in ((0, "object"), (1, "experiment")):
        for name in sorted({key[position] for key in psnr}):
            groups[f"{label}: {name}"] = [cell for key, cell in psnr.items() if key[position] == name]
    summary = {name: summarize(group) for name, group in groups.items()}
    summary["SSIM, all"] = summarize(list(cells["SSIM"].values()))
    del summary["SSIM, all"]["choice"]
    for item in summary["SSIM, all"]["agreement"].values():
        if item:
            item.pop("same_tier")  # Tiers are defined in dB.

    timing = {}
    timing_path = run_root / "timings.jsonl"
    if timing_path.is_file():
        for line in timing_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            timing.setdefault(record["kind"], []).append(record["seconds"])
        timing = {name: {"n": len(values), "median_seconds": float(np.median(values))} for name, values in timing.items()}

    repetitions = [len(cell["base"]) for cell in psnr.values()]
    overall = summary["all"]
    lines = [
        "Full vs base-initialized reconstruction, mean over 14 test views, gains in dB",
        f"{len(psnr)} object/experiment pairs, {min(repetitions)} to {max(repetitions)} repetitions each",
        "",
        "1. Run-to-run spread (standard deviation between repetitions, dB)",
        f"{'':16}{'pooled':>9}{'median':>9}{'95%':>9}{'max range':>11}{'n':>6}",
    ]
    for name, item in overall["spread"].items():
        lines.append(f"{name:16}{item['pooled_sd']:9.4f}{item['median_sd']:9.4f}{item['p95_sd']:9.4f}"
                     f"{item['max_range']:11.4f}{item['n']:6}")
    lines += ["", "2. Agreement of the gains (rows 1 and 2 are the noise ceilings for row 3)",
              f"{'':42}{'Pearson':>9}{'Spearman':>9}{'in set':>8}{'best':>7}{'tier':>7}{'|diff|':>8}{'diff':>8}"]
    for name, item in overall["agreement"].items():
        if item:
            lines.append(f"{name:42}{item['pearson']:9.3f}{item['spearman']:9.3f}"
                         f"{item['spearman_within_view_set']:8.3f}{item['same_best_candidate']:7.1%}"
                         f"{item['same_tier']:7.1%}{item['mean_abs_difference']:8.3f}{item['mean_difference']:+8.3f}")
    lines.append("in set: mean Spearman among the candidates of one view set; diff: first minus second")
    if overall["choice"]:
        lines += ["", "3. Mean full gain of the candidate picked by (measured in another repetition)",
                  "   " + ", ".join(f"{name} {value:.3f} dB" for name, value in overall["choice"].items())]
    lines += ["", "4. By object and experiment (spread: pooled SD of the gain; agreement: other repetition)",
              f"{'':40}{'SD base-init':>13}{'SD full':>9}{'Pearson':>9}{'in set':>8}{'diff':>8}"]
    for name, item in summary.items():
        pair = item["agreement"]["base-init vs full, other repetition"]
        if ":" in name and pair:
            lines.append(f"{name:40}{item['spread']['base-init gain']['pooled_sd']:13.4f}"
                         f"{item['spread']['full gain']['pooled_sd']:9.4f}{pair['pearson']:9.3f}"
                         f"{pair['spearman_within_view_set']:8.3f}{pair['mean_difference']:+8.3f}")
    if timing:
        lines += ["", "5. Training seconds per reconstruction, scoring excluded: " + ", ".join(
            f"{name} {item['median_seconds']:.1f} (n={item['n']})" for name, item in timing.items())]
    text = "\n".join(lines) + "\n"

    output.mkdir(parents=True, exist_ok=True)
    (output / "report.txt").write_text(text, encoding="utf-8")
    (output / "report.json").write_text(json.dumps({"timing": timing, **summary}, indent=2), encoding="utf-8")
    with (output / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["object", "experiment", "repetition", "candidate",
                         *(f"{metric.lower()}_{name}" for metric in cells for name in ("base", "base_init", "full"))])
        for key, cell in psnr.items():
            for r in range(len(cell["base"])):
                for c, name in enumerate(cell["ids"]):
                    row = [*key, cell["repetitions"][r], name]
                    for metric in cells:
                        item = cells[metric][key]
                        row += [item["base"][r], item["short"][r, c], item["full"][r, c]]
                    writer.writerow(row)
    print(text, end="")
    print(f"Written to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("run")
    command.add_argument("--repetitions", type=int, default=3)
    command.add_argument("--object-id", action="append")
    command.add_argument("--experiment-id", action="append")
    command.add_argument("--threads", type=int, help="CPU threads for the cube-face renders")
    command.add_argument("--deadline", type=float, help="Unix time after which no new work starts")
    command.add_argument("--smoke-test", action="store_true",
                         help="Three candidates with very few iterations; use a separate FASTGS_RUN_ROOT")
    command = commands.add_parser("report")
    command.add_argument("--run-root", type=Path, required=True)
    command.add_argument("--output", type=Path, help="Default: RUN_ROOT/report")
    args = parser.parse_args(argv)
    if args.command == "report":
        return report(args)
    if args.repetitions < 2:
        parser.error("--repetitions must be at least 2")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
