"""Candidate camera token with learned cross-attention on all DA3 patch tokens of the context.

Arms (PatchAttentionHead, src/models/heads/patch_attention.py):
  patch_rays       control: the patches' rays in the candidate frame, without token content
  patch_xattn      the same plus the DA3 patch tokens (layers 15 and 23, PCA 128 each)
  patch_xattn_da3  patch_xattn plus the pose_da3 candidate features (hull/depth 30 + PCA of DA3 readouts)

Three steps, because the workstation has no GPU and the labels are not on the cluster:
  inputs  (workstation)  labels, cameras and split -> one portable file
  fit     (cluster)      trains every arm, six-class scheme and seed -> checkpoints and logits for I/J and K/L
  score   (workstation)  metrics and paired object bootstraps, also against earlier runs on the same data
FASTGS_IJKL_DATA selects the data directory, as in run.py (default data/fastgs-ijkl).

Seeds 77-79, checkpoints by validation RPS (I/J). K/L is predicted once, with the selected checkpoint.
"""
import argparse
from argparse import Namespace
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import numpy as np
import torch

from src.data import pose_jitter
from src.features.patch_tokens import SIDE, load_patches
from src.models.classifier import classification_loss, decode_probabilities, ranked_probability_score
from src.models.heads import PatchAttentionHead
from src.utils.file_io import atomic_save

DATA = Path(os.environ.get("FASTGS_IJKL_DATA", HERE.parents[1] / "data/fastgs-ijkl"))
SEEDS = (77, 78, 79)
SCHEMES = ("fixed", "dynamic")
SPLITS = ("validation", "test")
ARMS = {"patch_rays": (False, False), "patch_xattn": (True, False), "patch_xattn_da3": (True, True)}  # tokens, extras
RECIPE = dict(lr=1e-3, weight_decay=.05, smoothing=.1, batch=128, dropout=.2, width=128, layers=2, heads=4, hidden=32,
              epochs=40, warmup_epochs=1, clip=1., keep_patches=.5, pose_jitter=pose_jitter.DEFAULT)
BASE, CONTEXT = "run-20261216", "context-first-20261218"
REFERENCES = (("base", "pose"), ("base", "pose_da3"), ("context", "ctx_pool"), ("context", "ctx_pool_da3"))
PAIRS = [("patch_xattn", "patch_rays"), ("patch_xattn_da3", "patch_xattn")]
METRICS = ("within_context_spearman", "selection_regret_db", "accuracy", "top2_accuracy")


def pose_da3_features(path, keys, training):
    """The standardized pose_da3 features of run.py (hull/depth 30 + PCA of the DA3 readouts) from tokens.pt."""
    from src.features.loading import pca, token_blocks
    cache = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    index = {k: j for j, k in enumerate(cache["keys"])}
    missing = sum(k not in index for k in keys)
    if missing:
        raise ValueError(f"{path} misses {missing} of {len(keys)} actions (images or cameras differ).")
    order = torch.tensor([index[k] for k in keys])
    blocks = dict(visible=cache["visible"][order].float(),
                  context=cache["context_tokens"][cache["context_index"][order], -1].float())
    raw = torch.cat((cache["hull"][order].float(), cache["geometry"][order].float(),
                     pca(token_blocks(blocks, "da3"), training)), 1)
    features = (raw - raw[training].mean(0)) / raw[training].std(0, unbiased=False).clamp_min(1e-5)
    return features, cache["identity"]


def patch_rays(relative, intrinsics, patch):
    """Rays of patch centres in the candidate frame.

    relative [..., 9] (relative_camera_poses without its flag), intrinsics [..., 4] normalized, patch [...]
    -> [..., 6]: the camera centre as relative_camera_poses scales it, and the unit direction."""
    x = ((patch % SIDE) + .5) / SIDE
    y = (torch.div(patch, SIDE, rounding_mode="floor") + .5) / SIDE
    fx, fy, cx, cy = intrinsics.unbind(-1)
    first, second = relative[..., 3:6], relative[..., 6:9]
    direction = (((x - cx) / fx)[..., None] * first + ((y - cy) / fy)[..., None] * second
                 + torch.linalg.cross(first, second))
    return torch.cat((relative[..., :3], torch.nn.functional.normalize(direction, dim=-1)), -1)


def patch_batch(data, rows, keep=1., relative=None):
    """Padded head inputs of the given actions. keep < 1 draws that fraction of each context's patches."""
    contexts = data["context_of"][rows]
    patches = data["patches"]
    start = patches["offsets"][contexts]
    count = patches["offsets"][contexts + 1] - start
    if keep < 1:
        position = torch.arange(int(count.max()), device=rows.device)
        order = torch.rand(len(rows), len(position), device=rows.device)
        order = order.masked_fill(position >= count[:, None], 2.).argsort(1)
        count = (count * keep).ceil().long()
        local = order[:, :int(count.max())]
    else:
        local = torch.arange(int(count.max()), device=rows.device).expand(len(rows), -1)
    mask = torch.arange(local.shape[1], device=rows.device) < count[:, None]
    index = (start[:, None] + local).masked_fill(~mask, 0)
    view = patches["view"][index].masked_fill(~mask, 0)
    actions = torch.arange(len(rows), device=rows.device)[:, None]
    rays = patch_rays((data["relative"][rows] if relative is None else relative)[actions, view], data["intrinsics"][rows][actions, view],
                      patches["patch"][index])
    return index, rays, mask


def logits(model, data, rows, arm, keep=1., rotation=None):
    """With a rotation per lattice camera (src/data/pose_jitter.py), rays and candidate pose follow the rotated cameras."""
    with_tokens, with_extra = ARMS[arm]
    relative, candidate = data["relative"][rows], data["candidate"][rows]
    if rotation is not None:
        relative, _, candidate = pose_jitter.pose_inputs(data["cameras"], rows, rotation)
    index, rays, mask = patch_batch(data, rows, keep, relative)
    tokens = data["patches"]["tokens"][index].float() if with_tokens else None
    extra = data["extra"][rows] if with_extra else data["extra"][rows, :0]
    with torch.autocast(rows.device.type, dtype=torch.bfloat16, enabled=rows.device.type == "cuda"):
        out = model(tokens, rays, mask, candidate, data["views"][rows], extra)
    return out.float()


def build(arm, data):
    with_tokens, with_extra = ARMS[arm]
    return PatchAttentionHead(data["patches"]["tokens"].shape[1] if with_tokens else 0,
                              data["extra"].shape[1] if with_extra else 0, width=RECIPE["width"],
                              layers=RECIPE["layers"], heads=RECIPE["heads"], dropout=RECIPE["dropout"],
                              hidden_dim=RECIPE["hidden"], output_dim=6)


@torch.no_grad()
def predict(model, data, rows, arm):
    model.eval()
    return torch.cat([logits(model, data, part, arm) for part in rows.split(RECIPE["batch"])])


def fit(arm, scheme, seed, data, output):
    device = data["levels"][scheme].device
    torch.manual_seed(seed)
    levels = data["levels"][scheme]
    train, validation, test = (data["indices"][k] for k in ("train", *SPLITS))
    model = build(arm, data)
    with torch.no_grad():
        model.head[-1].bias.copy_(data["log_prior"][scheme].cpu())
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
    steps = -(-len(train) // RECIPE["batch"])
    warmup, total = steps * RECIPE["warmup_epochs"], steps * RECIPE["epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: min((i + 1) / warmup, 1.) * .5 * (
        1 + np.cos(np.pi * min(i / total, 1.))))
    best, best_epoch, best_state, history = float("inf"), 0, None, []
    if RECIPE["pose_jitter"] and "cameras" not in data:
        raise ValueError("The inputs file has no cameras for the pose jitter. Write it again with the inputs command.")
    jitter = pose_jitter.sampler(data["cameras"], RECIPE["pose_jitter"]) if RECIPE["pose_jitter"] else None
    step = 0
    started = time.monotonic()
    for epoch in range(1, RECIPE["epochs"] + 1):
        model.train()
        running = 0.
        for batch in train[torch.randperm(len(train), device=device)].split(RECIPE["batch"]):
            step += 1
            rotation = jitter.rotations(seed, step)[0] if jitter else None
            loss = classification_loss(logits(model, data, batch, arm, RECIPE["keep_patches"], rotation), levels[batch],
                                       "softmax-ce", label_smoothing=RECIPE["smoothing"])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), RECIPE["clip"])
            optimizer.step()
            scheduler.step()
            running += loss.detach() * len(batch)
        rps = float(ranked_probability_score(predict(model, data, validation, arm).softmax(1), levels[validation]))
        history.append((float(running) / len(train), rps))
        if rps < best:
            best, best_epoch = rps, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise ValueError(f"{arm}/{scheme}/seed{seed}: validation RPS was never finite.")
    model.load_state_dict(best_state)
    atomic_save(dict(arm=arm, scheme=scheme, seed=seed, model=best_state, best_epoch=best_epoch, val_rps=best,
                     history=torch.tensor(history), recipe=RECIPE, inputs=data["identity"],
                     patches=data["patches"]["identity"], tokens=data["tokens"],
                     logits={"validation": predict(model, data, validation, arm), "test": predict(model, data, test, arm)}),
                output / arm / scheme / f"seed{seed}.pt")
    print(f"{arm}/{scheme} seed={seed} best_epoch={best_epoch} val_rps={best:.5f} "
          f"({time.monotonic() - started:.0f}s)", flush=True)


def fit_all(args):
    data = torch.load(args.inputs, map_location="cpu", weights_only=True)
    data["extra"], data["tokens"] = torch.zeros(len(data["views"]), 0), None
    if any(ARMS[arm][1] for arm in args.arms.split(",")):
        if args.tokens is None:
            raise ValueError("Arms with the pose_da3 features need --tokens.")
        data["extra"], data["tokens"] = pose_da3_features(args.tokens, data["keys"], data["indices"]["train"])
    started = time.monotonic()
    patches = load_patches(args.patches, data["contexts"], args.device)
    if not torch.equal(patches["views"][data["context_of"]], data["views"]):
        raise ValueError("Patch tokens and inputs disagree on the number of context views.")
    print(f"{len(patches['tokens'])} patch tokens of {len(data['contexts'])} contexts "
          f"({patches['tokens'].numel() * 2 / 1e9:.1f} GB) in {time.monotonic() - started:.0f}s", flush=True)

    def move(value):
        if isinstance(value, dict):
            return {k: move(v) for k, v in value.items()}
        return value.to(args.device) if torch.is_tensor(value) else value

    data = {**move(data), "patches": patches}
    for seed in SEEDS:
        for scheme in SCHEMES:
            for arm in args.arms.split(","):
                path = args.output / arm / scheme / f"seed{seed}.pt"
                if path.is_file():
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    if (saved["inputs"], saved["patches"], saved["tokens"], saved["recipe"]) != (
                            data["identity"], patches["identity"], data["tokens"], RECIPE):
                        raise ValueError(f"{path} belongs to another configuration. Choose another output directory.")
                    continue
                fit(arm, scheme, seed, data, args.output)


def local_state(args):
    """Samples, split and tiers as run.py sets them up, with its feature blocks if args.tokens is given."""
    import run
    samples = run.load_actions(run.DATA / "view14.jsonl")
    indices, _ = run.split_indices(samples)
    gains = run.signed_gains(samples)
    run.STATE.update(samples=samples, indices=indices, gains=gains, pose=run.classifier_inputs(samples))
    run.STATE["tiers"] = {s: run.tiers(gains, indices["train"], s) for s in SCHEMES}
    rows = sorted(i for part in indices.values() for i in part)
    if args.tokens is None:
        return run, samples, indices, gains, rows
    tokens = Namespace(tokens=args.tokens, lvsm_features=run.DATA / "lvsm-features.pt", synthetic=False)
    run.STATE["blocks"], skipped, _ = run.feature_blocks(tokens, samples, rows)
    if "pose_da3" not in run.STATE["blocks"]:
        raise ValueError(f"pose_da3 features unavailable: {skipped.get('pose_da3')}")
    return run, samples, indices, gains, rows


def write_inputs(args):
    from context_first import pose9
    from lvsm_features import context_identity, feature_identity
    from src.data.batches import collate_cameras
    from src.data.records import digest, sample_key
    from src.utils.file_io import image_hashes
    from src.utils.geometry import RELATIVE_POSE_DIM, apply_frame, context_frame
    run, samples, indices, gains, _ = local_state(args)
    cameras = collate_cameras(samples)
    mask = cameras["mask"]
    frame, scale = context_frame(cameras["context_poses"].reshape(*mask.shape, 4, 4), mask)
    candidate = pose9(apply_frame(cameras["candidate_pose"].reshape(-1, 1, 4, 4), frame, scale)[:, 0])
    relative = run.STATE["pose"].reshape(len(samples), -1, RELATIVE_POSE_DIM + 1)[..., :-1]
    hashes = image_hashes(samples)
    keys = [context_identity(s, hashes) for s in samples]
    contexts = list(dict.fromkeys(keys))
    position = {c: j for j, c in enumerate(contexts)}
    held_out = {keys[i] for name in SPLITS for i in indices[name]}
    if held_out & {keys[i] for i in indices["train"]}:
        raise ValueError("A context occurs in training and in validation or test.")
    data = dict(contexts=contexts, keys=[feature_identity(s, hashes) for s in samples],
                context_of=torch.tensor([position[k] for k in keys]), views=mask.sum(1),
                relative=relative.clone(), intrinsics=cameras["context_intrinsics"], candidate=candidate,
                indices={k: torch.tensor(v) for k, v in indices.items()},
                levels={s: run.STATE["tiers"][s][1] for s in SCHEMES},
                log_prior={s: run.STATE["tiers"][s][2] for s in SCHEMES})
    data["cameras"] = run.jitter_state()
    data["identity"] = digest([[sample_key(s) for s in samples], data["keys"], gains.tolist()])
    atomic_save(data, args.output)
    print(f"{args.output}: {len(samples)} actions, {len(contexts)} contexts, "
          f"{args.output.stat().st_size / 1e6:.0f} MB", flush=True)


@torch.no_grad()
def score(args):
    import compare_runs
    import context_first
    from experiments.fastgs_extended_data import study
    from src.utils.scoring import classification_metrics
    run, samples, indices, gains, rows = local_state(args)
    arms = [a for a in ARMS if (args.run / a).is_dir()]
    if not arms:
        raise ValueError(f"No fitted arms in {args.run}.")
    expected = torch.load(args.inputs, map_location="cpu", weights_only=True)["identity"]
    results, per_seed, summary = {}, [], []
    for arm in arms:
        for s in SCHEMES:
            calibration, levels, _, _ = run.STATE["tiers"][s]
            saved = [torch.load(args.run / arm / s / f"seed{seed}.pt", map_location="cpu", weights_only=True)
                     for seed in SEEDS]
            if any(c["inputs"] != expected for c in saved):
                raise ValueError(f"{arm}/{s} was fitted on other inputs than {args.inputs}.")
            for split in SPLITS:
                part = [samples[i] for i in indices[split]]
                y, target = gains[indices[split]], levels[indices[split]]
                hits, rankings, seeds = [], [], []
                for c in saved:
                    prediction = decode_probabilities(c["logits"][split], calibration.representatives)
                    metrics = classification_metrics(part, prediction, y, target)
                    top2 = prediction.probabilities.argsort(dim=1, descending=True, stable=True)[:, :2]
                    hits.append(torch.stack((prediction.tier == target, (top2 == target[:, None]).any(1))).numpy())
                    rankings.append(study.per_object_ranking(part, prediction.expected_tier.numpy(), y.numpy()))
                    seeds.append({"arm": arm, "scheme": s, "split": split, "seed": c["seed"],
                                  "best_epoch": c["best_epoch"], "rps": metrics["rps"], **{k: metrics[k] for k in METRICS}})
                per_seed += seeds
                results[arm, s, split] = np.mean(hits, axis=0), rankings
                summary.append({"split": split, "arm": arm, "scheme": s,
                                **{k: float(np.mean([r[k] for r in seeds])) for k in (*METRICS, "rps", "best_epoch")}})
    compare_runs.TOKENS = args.tokens
    compare_runs.context_state(samples, indices, gains, rows, False)
    for source, arm in REFERENCES:
        for s in SCHEMES:
            for split in SPLITS:
                scorer, folder = (run, args.base_run) if source == "base" else (context_first, args.context_run)
                seeds, hits, rankings = scorer.score(arm, s, split, folder / arm / s)
                results[arm, s, split] = hits, rankings
                summary.append({"split": split, "arm": arm, "scheme": s,
                                **{k: float(np.mean([r[k] for r in seeds])) for k in (*METRICS, "rps")}})
    pairs = [(a, b) for a, b in PAIRS if a in arms and b in arms]
    pairs += [(a, b) for a in arms for _, b in REFERENCES]
    deltas = []
    for split in SPLITS:
        scenes = np.array([samples[i].scene_id for i in indices[split]])
        objects = sorted(set(scenes))
        positions = {o: np.flatnonzero(scenes == o) for o in objects}
        counts = np.array([len(positions[o]) for o in objects])
        draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
        for new, ref in pairs:
            for s in SCHEMES:
                a, b = results[new, s, split], results[ref, s, split]
                for k, metric in enumerate(METRICS):
                    if k < 2:
                        per_object = [{o: np.nanmean([r[o][k] if o in r else np.nan for r in x[1]]) for o in objects}
                                      for x in (b, a)]
                        d, lo, hi = study.bootstrap_delta(objects, *per_object, draws)
                    else:
                        diff = np.array([(a[0][k - 2, positions[o]] - b[0][k - 2, positions[o]]).sum() for o in objects])
                        boot = diff[draws].sum(1) / counts[draws].sum(1)
                        d, (lo, hi) = diff.sum() / counts.sum(), np.quantile(boot, (.025, .975))
                    deltas.append({"split": split, "comparison": f"{new} - {ref}", "scheme": s, "metric": metric,
                                   "delta": float(d), "low": float(lo), "high": float(hi)})
    for name, table in (("by_seed", per_seed), ("summary", summary), ("paired_deltas", deltas)):
        study.write_csv(args.run / f"{name}.csv", table)
    for row in summary:
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    for r in deltas:
        mark = "*" if r["low"] > 0 or r["high"] < 0 else ""
        print(f"{r['split'][:4]} {r['comparison']:32s} {r['scheme']:7s} {r['metric'][:12]:12s} "
              f"{r['delta']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}] {mark}", flush=True)


def add_score_options(command):
    command.add_argument("--run", type=Path, required=True, help="Output directory of the fits")
    command.add_argument("--inputs", type=Path, default=DATA / "patch-inputs.pt")
    command.add_argument("--tokens", type=Path, default=DATA / "tokens-v3.pt")
    command.add_argument("--base-run", type=Path, default=HERE / "output" / BASE, help="run.py output on the same data")
    command.add_argument("--context-run", type=Path, default=HERE / "output" / CONTEXT,
                         help="context_first.py output on the same data")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("inputs")
    command.add_argument("--output", type=Path, default=DATA / "patch-inputs.pt")
    command.set_defaults(tokens=None)
    command = commands.add_parser("fit")
    command.add_argument("--inputs", type=Path, required=True)
    command.add_argument("--patches", type=Path, required=True, help="Output directory of src.features.patch_tokens")
    command.add_argument("--tokens", type=Path, help="tokens.pt of src.features.tokens, for patch_xattn_da3")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--arms", default=",".join(ARMS))
    command.add_argument("--epochs", type=int, default=RECIPE["epochs"])
    pose_jitter.add_option(command)
    command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    add_score_options(commands.add_parser("score"))
    args = parser.parse_args()
    if args.command == "inputs":
        torch.set_num_threads(4)
        write_inputs(args)
    elif args.command == "fit":
        if unknown := set(args.arms.split(",")) - set(ARMS):
            parser.error(f"Unknown arms: {', '.join(sorted(unknown))}")
        RECIPE["epochs"], RECIPE["pose_jitter"] = args.epochs, args.pose_jitter
        fit_all(args)
    else:
        torch.set_num_threads(4)
        score(args)


if __name__ == "__main__":
    main()
