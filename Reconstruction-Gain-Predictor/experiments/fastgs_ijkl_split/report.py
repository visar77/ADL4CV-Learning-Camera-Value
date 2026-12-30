"""Readable report of a run.py output: overview.md and one per-class error plot per experiment.

Replays the saved checkpoints on the test cohorts K/L, checks the replay against summary.csv,
and plots top-1/top-2 error per true tier (plot_class_errors.py of the head-capacity study) as
class_errors/<arm>-<scheme>.png.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "experiments/fastgs_six_class_head_capacity")]

import numpy as np
import torch

import run
from plot_class_errors import plot, summarize

LABELS = {
    "pose": "Pose encoder", "lvsm": "LVSM + MLP", "pose_lvsm": "Pose + LVSM", "pose_hull": "Pose + hull",
    "pose_texture": "Pose + texture", "da3": "DA3 tokens + MLP", "pose_da3": "Pose + DA3",
    "pose_da3_texture": "Pose + DA3 + texture", "pose_dino": "Pose + DINOv3",
    "pose_lvsmtok": "Pose + LVSM tokens", "pose_all": "Pose + all tokens",
    "pose_attn": "Pose encoder + attention", "pose_da3_attn": "Pose + DA3 + attention",
    "pose_dino_attn": "Pose + DINOv3 + attention", "pose_lvsmtok_attn": "Pose + LVSM tokens + attention",
}
INPUTS = {
    "pose": "relative camera poses only",
    "lvsm": "LVSM candidate embedding (768-D), MLP 32",
    "pose_lvsm": "poses + LVSM candidate embedding (768-D)",
    "pose_hull": "poses + visual hull (10) + projected DA3 depth (20)",
    "pose_texture": "poses + image texture statistics (8)",
    "da3": "hull/depth (30) + PCA of DA3 tokens (192), MLP 32, no pose encoder",
    "pose_da3": "poses + hull/depth (30) + PCA of DA3 tokens (192)",
    "pose_da3_texture": "pose_da3 + texture (8)",
    "pose_dino": "poses + hull/depth (30) + PCA of DINOv3 tokens (192)",
    "pose_lvsmtok": "poses + hull/depth (30) + PCA of LVSM encoder tokens (128)",
    "pose_all": "pose_da3 + DINOv3 and LVSM-token PCA blocks",
    "pose_attn": "relative camera poses, self-attention over views before pooling",
    "pose_da3_attn": "pose_da3 inputs, self-attention over views before pooling",
    "pose_dino_attn": "pose_dino inputs, self-attention over views before pooling",
    "pose_lvsmtok_attn": "pose_lvsmtok inputs, self-attention over views before pooling",
}


def setup(args):
    samples = run.load_actions(run.DATA / "view14.jsonl")
    indices, _ = run.split_indices(samples)
    gains = run.signed_gains(samples)
    run.STATE.update(samples=samples, indices=indices, gains=gains, pose=run.classifier_inputs(samples))
    run.STATE["tiers"] = {s: run.tiers(gains, indices["train"], s) for s in run.SCHEMES}
    rows = sorted(i for part in indices.values() for i in part)
    blocks, skipped, _ = run.feature_blocks(args, samples, rows)
    if skipped:
        raise ValueError(f"Features missing for {sorted(skipped)}")
    run.STATE["blocks"] = blocks


@torch.no_grad()
def replay(arm, scheme, output):
    data, dim = run.prepare(arm, scheme)
    head = run.build(arm, dim).eval()
    rows = run.STATE["indices"]["test"]
    levels = data["levels"][rows].numpy()
    errors = []
    for seed in run.SEEDS:
        state = torch.load(output / arm / scheme / "checkpoints" / f"mlp-32-seed{seed}.pt", map_location="cpu",
                           weights_only=True)
        head.load_state_dict(state["model"])
        ranked = head(data["features"][rows]).softmax(1).argsort(dim=1, descending=True, stable=True).numpy()
        matches = ranked[:, :2] == levels[:, None]
        errors.append(np.column_stack((~matches[:, 0], ~matches.any(axis=1))))
    objects = np.array([run.STATE["samples"][i].scene_id for i in rows])
    return levels, objects, np.mean(errors, axis=0)


def tier_labels(scheme):
    cutoffs = run.STATE["tiers"][scheme][0].cutoffs.tolist()
    edges = [f"{c:.2f}".rstrip("0").rstrip(".") for c in cutoffs]
    return ["≤ 0"] + [f"{a}–{b}" for a, b in zip(edges, edges[1:])] + [f"> {edges[-1]}"]


def table(summary, split, schemes=run.SCHEMES):
    head = "| Model | Inputs | " + " | ".join(f"{m} ({s})" for s in schemes for m in ("Top-1", "Top-2")) + \
           " | " + " | ".join(f"Spearman ({s}) | Regret dB ({s})" for s in schemes) + " |"
    lines = [head, "|" + " --- |" * (2 + 4 * len(schemes))]
    best = {}
    for s in schemes:
        part = [r for r in summary if r["split"] == split and r["scheme"] == s]
        best[s] = dict(accuracy=max(float(r["accuracy"]) for r in part), top2=max(float(r["top2_accuracy"]) for r in part),
                       spearman=max(float(r["within_context_spearman"]) for r in part),
                       regret=min(float(r["selection_regret_db"]) for r in part))
    for arm in run.ARMS:
        cells = [LABELS[arm], INPUTS[arm]]
        rank = []
        for s in schemes:
            r = next(r for r in summary if r["split"] == split and r["arm"] == arm and r["scheme"] == s)
            for key, metric in (("accuracy", "accuracy"), ("top2_accuracy", "top2")):
                v = 100 * float(r[key])
                cells.append(f"**{v:.1f}%**" if np.isclose(v, 100 * best[s][metric]) else f"{v:.1f}%")
            sp, rg = float(r["within_context_spearman"]), float(r["selection_regret_db"])
            rank += [f"**{sp:.3f}**" if np.isclose(sp, best[s]["spearman"]) else f"{sp:.3f}",
                     f"**{rg:.3f}**" if np.isclose(rg, best[s]["regret"]) else f"{rg:.3f}"]
        lines.append("| " + " | ".join(cells + rank) + " |")
    return "\n".join(lines)


def delta_table(deltas, split, comparisons):
    metrics = (("accuracy", "Top-1 (points)", 100), ("top2_accuracy", "Top-2 (points)", 100),
               ("within_context_spearman", "Spearman", 1), ("selection_regret_db", "Regret (dB, lower is better)", 1))
    lines = ["| Comparison | " + " | ".join(m[1] for m in metrics) + " |", "|" + " --- |" * (1 + len(metrics))]
    for key, label in comparisons:
        cells = [label]
        for metric, _, scale in metrics:
            r = next((r for r in deltas if r["split"] == split and r["comparison"] == key and r["metric"] == metric), None)
            if r is None:
                cells.append("–")
                continue
            d, lo, hi = (scale * float(r[k]) for k in ("delta", "paired_object_95_low", "paired_object_95_high"))
            good = (d < 0) if metric == "selection_regret_db" else (d > 0)
            mark = "" if lo <= 0 <= hi else (" ✓" if good else " ✗")
            fmt = "{:+.1f}" if scale == 100 else "{:+.3f}"
            cells.append(f"{fmt.format(d)} [{fmt.format(lo)}, {fmt.format(hi)}]{mark}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "output/run-20261216")
    parser.add_argument("--lvsm-features", type=Path, default=run.ROOT / "data/fastgs-ijkl/lvsm-features.pt")
    parser.add_argument("--tokens", type=Path, default=run.ROOT / "data/fastgs-ijkl/tokens.pt")
    args = parser.parse_args()
    torch.set_num_threads(8)
    setup(SimpleNamespace(lvsm_features=args.lvsm_features, tokens=args.tokens, synthetic=False))
    summary = list(csv.DictReader((args.run / "summary.csv").open()))
    deltas = list(csv.DictReader((args.run / "paired_deltas.csv").open()))
    protocol = json.loads((args.run / "protocol.json").read_text())
    plots = args.run / "class_errors"
    plots.mkdir(exist_ok=True)
    test_objects = len({run.STATE["samples"][i].scene_id for i in run.STATE["indices"]["test"]})
    for arm in run.ARMS:
        for scheme in run.SCHEMES:
            levels, objects, errors = replay(arm, scheme, args.run)
            saved = next(r for r in summary if r["split"] == "test" and r["arm"] == arm and r["scheme"] == scheme)
            np.testing.assert_allclose(1 - errors.mean(0), [float(saved["accuracy"]), float(saved["top2_accuracy"])],
                                       atol=1e-6)
            rows = summarize(levels, objects, errors)
            with (plots / f"{arm}-{scheme}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            cutoffs = ", ".join(f"{c:.3g}" for c in protocol["cutoffs"][scheme])
            plot(rows, plots, test_objects, run.SEEDS,
                 overall_accuracy={"top1": 100 * float(saved["accuracy"]), "top2": 100 * float(saved["top2_accuracy"])},
                 tier_labels=tier_labels(scheme), model_label=LABELS[arm],
                 training_details=[("Inputs", INPUTS[arm]),
                                   ("Boundaries", f"{scheme}: {cutoffs} dB  ·  labels: mean PSNR gain over 14 test views")],
                 dataset="Test cohorts K + L", filename=f"{arm}-{scheme}", formats=("png",))
            print(f"{arm}/{scheme}: replay matches summary.csv; plotted", flush=True)

    vs = lambda ref, s: [(f"{a}/{s} - {ref}/{s}", f"{LABELS[a]} vs {LABELS[ref]}") for a in run.ARMS if a != ref]
    cut = protocol["cutoffs"]
    text = [f"# Cohort split results: {args.run.name}", "",
            "Train = all sweeps except I–L (959 objects, 28,629 actions); validation = cohorts I + J "
            "(191 objects, 5,725 actions); test = cohorts K + L (183 objects, 5,445 actions). Labels: PSNR gain "
            "averaged over all 14 test views, six classes. Mean of seeds 77–79.", "",
            f"- **Fixed** boundaries: {', '.join(f'{c:g}' for c in cut['fixed'])} dB",
            f"- **Dynamic** boundaries (train quantiles): {', '.join(f'{c:.3f}' for c in cut['dynamic'])} dB", "",
            "Top-1/top-2 are not comparable between fixed and dynamic (different classes). Spearman (within one "
            "base-view set, higher is better) and regret (gain lost against the best candidate, lower is better) "
            "use the true gains and are comparable. Bold = best in its column.", "",
            "## Test (K + L)", "", table(summary, "test"), "",
            "## Validation (I + J)", "", table(summary, "validation"), "",
            "## Paired comparisons on test", "",
            "Mean difference [95% paired object-bootstrap interval]. ✓ = significantly better, ✗ = significantly "
            "worse, no mark = interval includes 0.", "",
            "### Against the pose encoder (fixed boundaries)", "", delta_table(deltas, "test", vs("pose", "fixed")), "",
            "### Against LVSM (fixed boundaries)", "", delta_table(deltas, "test", vs("lvsm", "fixed")), "",
            "### Against Pose + DA3 (fixed boundaries)", "", delta_table(deltas, "test", vs("pose_da3", "fixed")), "",
            "### Dynamic minus fixed boundaries", "",
            "Only ranking metrics are comparable here.", "",
            delta_table(deltas, "test", [(f"{a}/dynamic - {a}/fixed", LABELS[a]) for a in run.ARMS]), "",
            "## Per-class error plots", "",
            "`class_errors/<arm>-<scheme>.png` (test K + L; CSVs alongside):", "",
            "| Model | Fixed | Dynamic |", "| --- | --- | --- |",
            *[f"| {LABELS[a]} | [{a}-fixed.png](class_errors/{a}-fixed.png) | "
              f"[{a}-dynamic.png](class_errors/{a}-dynamic.png) |" for a in run.ARMS], ""]
    heur = [r for r in summary if r["arm"].startswith("heuristic")]
    if heur:
        text += ["## Training-free hull scores", "", "| Score | Split | Spearman | Regret dB |", "| --- | --- | --- | --- |",
                 *[f"| {r['arm'].split(':')[1]} | {r['split']} | {float(r['within_context_spearman']):.3f} | "
                   f"{float(r['selection_regret_db']):.3f} |" for r in heur], ""]
    (args.run / "overview.md").write_text("\n".join(text))
    print(f"Wrote {args.run / 'overview.md'}")


if __name__ == "__main__":
    main()
