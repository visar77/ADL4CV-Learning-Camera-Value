"""Cluster step after src/features/jittered.py: fit our models and the learned baselines on jittered features, one seed.

  hl_reg_wide, hl_reg_wide_da3, per_view, per_view_da3      the models of fit_models.py
  pose, pose_hull, pose_texture                             the small heads of baselines/learned.py
  lvsm, pose_lvsm                                           the same, only if the features were extracted with --decode

Label rules, networks and recipes are theirs. Different is only the input: in every training step each context draws one
of its camera variants, the true cameras included, and all inputs come from it: backbone features, hull, depth, texture
and poses. PCA and standardization are fitted on the true cameras of the training objects. Validation and test use the true cameras.

  python experiments/gain_rules/train_jittered.py prepare --features F --output O    -> O/inputs.pt and O/vin-inputs.pt
  python experiments/gain_rules/train_jittered.py fit --output O                     -> O/models/<model>/{seed77,scores,classes}.pt
"""
import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "redundant_views")]

import torch
from torch import nn

from baselines.data import DATA, load_labelled, save_scores
from baselines.per_view.model import TestViewHead, camera_inputs
from baselines.ranking import write_csv
from lvsm_features import context_identity
from src.data.gain_rules import CLASSES, CUTOFFS, RULES, SEEDS, classes, mask_negative_views
from src.data.pose_jitter import pose_inputs
from src.data.records import digest, sample_key
from src.features.loading import PCA_DIM, VIEW_BACKBONES, VIEW_PCA, fit_pca
from src.models.classifier import classification_loss, ranked_probability_score
from src.models.heads import ContextFirstHead, PoseGainHead
from src.utils.file_io import atomic_save, image_hashes
from src.utils.geometry import relative_camera_poses
from train import SCHEDULER_OPTIONS
from zero_split import ZeroSplitHLGaussLoss

BATCH, EPOCHS = 128, 100
GEOMETRY = 30  # leading hull and depth columns of the candidate features; they get no noise
OURS = dict(lr=1e-3, weight_decay=.05)
SMALL = dict(lr=3e-3, weight_decay=.1)
HEAD = dict(width=64, context_layers=0, heads=4, dropout=.4, hidden_dim=32)
NOISE = .5


class ViewLoss(ZeroSplitHLGaussLoss):
    """Mean over the test views whose gain is known, NaN marks the ones to ignore."""

    def forward(self, logits, gains, weight=None):
        known = ~gains.isnan()
        return super().forward(logits[known], gains[known])


def histogram(loss, low, high):
    return loss(round((high - low) / .1), low, high)


# Inputs

def scaled(x, training):
    return (x - x[training].mean(0)) / x[training].std(0, unbiased=False).clamp_min(1e-5)


def prepare(features, output):
    samples, everything, candidates, gains = load_labelled()
    count = sum(map(len, candidates.values()))
    hashes = image_hashes(samples)
    names = [context_identity(s, hashes) for s in samples]
    contexts = list(dict.fromkeys(names))
    place = {c: i for i, c in enumerate(contexts)}
    context_of = torch.tensor([place[c] for c in names])
    members = [[] for _ in contexts]
    for i, c in enumerate(context_of.tolist()):
        members[c].append(i)
    trained = torch.zeros(len(contexts), dtype=torch.bool)
    trained[context_of[everything["train"]]] = True
    total = 1 + json.loads((features / "spec.json").read_text())["variants"]
    widest = max(len(s.context_poses) for s in samples)

    decoded = json.loads((features / "spec.json").read_text()).get("decode", False)
    fields = ("visible", "geometry", "hull", "texture", *(["lvsm"] if decoded else []))
    rows = {f: [] for f in (*fields, "candidate_poses", "context")}
    views = {name: [] for name in VIEW_BACKBONES}
    poses, sizes, intrinsics = [], [], torch.tensor([s.candidate_intrinsics for s in samples], dtype=torch.float32)
    row_at = torch.empty(len(samples), total, dtype=torch.long)  # action and variant -> line of the candidate features
    context_at = torch.empty(len(contexts), total, dtype=torch.long)  # the same for the context features
    lines = 0
    for c, name in enumerate(contexts):
        shard = torch.load(features / "shards" / f"{name}.pt", weights_only=True)
        if len(shard["variants"]) != (total if trained[c] else 1):
            raise ValueError(f"{name} has {len(shard['variants'])} camera variants.")
        where = {k: j for j, k in enumerate(shard["keys"])}
        pick = torch.tensor([where[sample_key(samples[i])] for i in members[c]])  # drops candidates below 0 dB
        for v, variant in enumerate(shard["variants"]):
            row_at[members[c], v:] = (lines + torch.arange(len(pick)))[:, None]  # held-out contexts only have variant 0
            context_at[c, v:] = len(poses)
            lines += len(pick)
            for f in (*fields, "candidate_poses"):
                rows[f].append(variant[f][pick])
            rows["context"].append(variant["context"].expand(len(pick), -1))
            size = len(variant["context_poses"])
            poses.append(torch.cat((variant["context_poses"], torch.eye(4).expand(widest - size, 4, 4))))
            sizes.append(size)
            for backbone, field in (("da3", variant["da3_views"]), ("dinov3", shard["dinov3_views"]), ("lvsm", variant["lvsm_views"])):
                views[backbone].append(field)
    rows = {f: torch.cat(x) for f, x in rows.items()}
    clean = torch.zeros(lines, dtype=torch.bool)
    clean[row_at[candidates["train"], 0]] = True  # reconstructed training candidates with their true cameras
    print(f"{len(contexts)} contexts, {len(poses)} context variants, {lines} candidate variants", flush=True)
    blocks = [fit_pca(x, clean, PCA_DIM) for x in (rows["visible"][:, 0], rows["visible"][:, 1], rows["context"])]
    extra = scaled(torch.cat((rows["hull"].float(), rows["geometry"].float(), *blocks), 1), clean)
    sizes = torch.tensor(sizes)
    clean_contexts = torch.zeros(len(poses), dtype=torch.bool)
    clean_contexts[context_at[trained, 0]] = True
    clean_views = clean_contexts.repeat_interleave(sizes)
    encoded = torch.cat([fit_pca(torch.cat(views[name]), clean_views, VIEW_PCA) for name in VIEW_BACKBONES], 1)
    encoded = (encoded - encoded[clean_views].mean(0)) / encoded[clean_views].std(0).clamp_min(1e-5)
    mask = torch.arange(widest)[None] < sizes[:, None]
    padded = torch.zeros(*mask.shape, encoded.shape[1])
    padded[mask] = encoded
    saved = torch.load(DATA / "view-gains.pt", weights_only=True)
    at = {k: j for j, k in enumerate(saved["identity"])}
    keys = [sample_key(s) for s in samples]
    single = torch.zeros(len(samples), saved["gains"].shape[1])
    single[:count] = saved["gains"][[at[k] for k in keys[:count]]]
    if (single.mean(1) - gains).abs().max() > 1e-3:
        raise ValueError("The single gains do not average to the labels.")
    data = dict(rules=RULES, keys=keys, gains=gains, single=mask_negative_views(single), everything=everything, candidates=candidates,
                context_of=context_of, row_at=row_at, context_at=context_at, views=padded, mask=mask, context_poses=torch.stack(poses),
                candidate_poses=rows["candidate_poses"], extra=extra, **({"lvsm": scaled(rows["lvsm"].float(), clean)} if decoded else {}),
                texture=scaled(rows["texture"].float(), clean), cameras=saved["cameras"])
    for name in ("views", "context_poses", "candidate_poses", "extra", "lvsm", "texture"):
        if name in data and not torch.isfinite(data[name]).all():
            raise ValueError(f"Nonfinite {name}")
    objects = {o: i for i, o in enumerate(sorted({s.scene_id for s in samples}))}
    tensors = lambda split: {k: torch.tensor(v) for k, v in split.items()}
    atomic_save(dict(rules=RULES, identity=digest([keys, names, gains.tolist()]), keys=keys, contexts=contexts, context_of=context_of,
                     views=torch.tensor([len(s.context_poses) for s in samples]), gains=gains, intrinsics=intrinsics,
                     object_of=torch.tensor([objects[s.scene_id] for s in samples]), indices=tensors(candidates), fitted=tensors(everything),
                     variant_poses=rows["candidate_poses"][row_at]), output / "vin-inputs.pt")
    atomic_save(data, output / "inputs.pt")  # last: its presence marks a finished step
    for split, part in everything.items():
        print(f"{split:10s} classes {torch.bincount(classes(gains[part]), minlength=CLASSES).tolist()}", flush=True)


# Models

D = {}


def cameras(rows, variants):
    """Cameras of a batch, as src/data/pose_jitter.py expects them, and the lines of its features."""
    c, r = D["context_at"][D["context_of"][rows], variants], D["row_at"][rows, variants]
    return dict(context_poses=D["context_poses"][c], candidate_pose=D["candidate_poses"][r], mask=D["mask"][c]), c, r


class Ours(nn.Module):
    """hl_reg_wide and per_view, with all three backbones or DA3 only for the context views."""

    def __init__(self, per_view, da3_only):
        super().__init__()
        self.per_view, self.columns = per_view, VIEW_PCA * (1 if da3_only else len(VIEW_BACKBONES))
        self.loss = histogram(ViewLoss, -.2, 10.) if per_view else histogram(ZeroSplitHLGaussLoss, -.2, 8.2)
        network = TestViewHead if per_view else ContextFirstHead
        self.network = network(self.columns + 9, D["extra"].shape[1], output_dim=len(self.loss.centers), **HEAD)
        target = self.targets(torch.as_tensor(D["everything"]["train"], device=D["gains"].device))
        prior = torch.stack([self.loss.to(target.device).targets(t[~t.isnan()]).mean(0) for t in target.reshape(len(target), -1).T]).mean(0)
        with torch.no_grad():
            self.network.head[-1].bias.copy_(prior.log().cpu())

    def targets(self, rows):
        return D["single"][rows] if self.per_view else D["gains"][rows]

    def forward(self, rows, variants):
        state, c, r = cameras(rows, variants)
        every = slice(None)
        relative, in_context, candidate, *test = (camera_inputs(state, every, D["cameras"]) if self.per_view
                                                  else pose_inputs(state, every))
        views, extra = D["views"][c][..., :self.columns], D["extra"][r]
        if self.training:
            views = views + NOISE * torch.randn_like(views)
            extra = torch.cat((extra[:, :GEOMETRY], extra[:, GEOMETRY:] + NOISE * torch.randn_like(extra[:, GEOMETRY:])), 1)
        return self.network(torch.cat((views, in_context), -1), state["mask"], relative, candidate, extra, *test)

    def objective(self, logits, rows):
        return self.loss(logits, self.targets(rows))

    def decode(self, logits):
        """Predicted gain in dB (per test view for per_view) and class."""
        p = logits.softmax(-1)
        gain = (p * self.loss.centers).sum(-1)
        if not self.per_view:
            return gain, (p @ self.loss.tier_matrix(p.new_tensor(CUTOFFS))).argmax(-1)
        zero = p[..., self.loss.centers < 0].sum(-1).mean(1) > .5  # most of the mass at 0 dB or below
        return gain, classes(gain.mean(1).clamp_min(1e-6)).masked_fill(zero, 0)

    def criterion(self, logits, rows):
        """What the checkpoint and the learning rate follow."""
        if self.per_view:
            return (self.decode(logits)[0].mean(1) - D["gains"][rows]).abs().mean()
        p = logits.softmax(-1) @ self.loss.tier_matrix(logits.new_tensor(CUTOFFS))
        return ranked_probability_score(p, D["levels"][rows])


class Small(nn.Module):
    """The heads of baselines/learned.py: standardized features, and except for lvsm the relative poses."""

    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        width = self.features(torch.zeros(1, dtype=torch.long, device=D["gains"].device)).shape[1]
        if arm == "lvsm":
            self.network = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Dropout(.2), nn.Linear(32, CLASSES))
            last = self.network[-1]
        else:
            self.network = PoseGainHead(width, .2, 32, output_dim=CLASSES)
            last = self.network.correction[-1]
        prior = torch.bincount(D["levels"][D["everything"]["train"]], minlength=CLASSES).float().cpu() + .5
        with torch.no_grad():
            last.bias.copy_((prior / prior.sum()).log())

    def features(self, r):
        return {"pose": D["extra"][r][:, :0], "pose_hull": D["extra"][r][:, :GEOMETRY], "pose_texture": D["texture"][r]}[
            self.arm] if "lvsm" not in self.arm else D["lvsm"][r]

    def forward(self, rows, variants):
        state, _, r = cameras(rows, variants)
        features = self.features(r)
        if self.arm != "lvsm":
            features = torch.cat((features, relative_camera_poses(state["context_poses"], state["candidate_pose"], state["mask"]).flatten(1)), 1)
        return self.network(features)

    def objective(self, logits, rows):
        return classification_loss(logits, D["levels"][rows], "softmax-ce", label_smoothing=.1)

    def decode(self, logits):
        """Expected class, which ranks the candidates, and most probable class."""
        p = logits.softmax(-1)
        return p @ torch.arange(CLASSES, dtype=p.dtype, device=p.device), p.argmax(-1)

    def criterion(self, logits, rows):
        return ranked_probability_score(logits.softmax(-1), D["levels"][rows])


MODELS = {"hl_reg_wide": (OURS, lambda: Ours(False, False)), "hl_reg_wide_da3": (OURS, lambda: Ours(False, True)),
          "per_view": (OURS, lambda: Ours(True, False)), "per_view_da3": (OURS, lambda: Ours(True, True)),
          **{arm: (SMALL, lambda arm=arm: Small(arm)) for arm in ("pose", "pose_hull", "pose_texture", "lvsm", "pose_lvsm")}}


@torch.no_grad()
def outputs(model, rows):
    """Logits with the true cameras."""
    model.eval()
    return torch.cat([model(part, torch.zeros_like(part)) for part in rows.split(1024)])


def fit(name, seed, device, epochs):
    recipe, build = MODELS[name]
    torch.manual_seed(seed)
    model = build().to(device)
    train, validation = (torch.tensor(D["everything"][k], device=device) for k in ("train", "validation"))
    optimizer = torch.optim.AdamW(model.parameters(), **recipe)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **SCHEDULER_OPTIONS)
    generator = torch.Generator().manual_seed(seed)
    contexts, variants = D["context_at"].shape
    best, best_epoch, best_state, history, started = float("inf"), 0, None, [], time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.
        for rows in train[torch.randperm(len(train), generator=generator).to(device)].split(BATCH):
            draw = torch.randint(variants, (contexts,), generator=generator).to(device)  # one variant per context and step
            loss = model.objective(model(rows, draw[D["context_of"][rows]]), rows)
            optimizer.zero_grad()
            loss.backward()
            if recipe is OURS:
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.detach() * len(rows)
        value = float(model.criterion(outputs(model, validation), validation))
        if not total.isfinite() or value != value:
            raise ValueError(f"{name}: nonfinite loss in epoch {epoch}.")
        scheduler.step(value)
        history.append(dict(epoch=epoch, train_loss=float(total) / len(train), validation=value, lr=optimizer.param_groups[0]["lr"]))
        if value < best:
            best, best_epoch = value, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"{name} seed {seed}: best epoch {best_epoch}, validation criterion {best:.4f} ({time.monotonic() - started:.0f} s)", flush=True)
    return dict(model=best_state, best_epoch=best_epoch, criterion=best, rules=RULES, seed=seed, history=history)


def fit_all(names, output, device, epochs):
    D.update(torch.load(output / "inputs.pt", weights_only=True))
    if D["rules"] != RULES:
        raise ValueError("The inputs were prepared under other rules.")
    D["levels"] = classes(D["gains"])
    for k, v in D.items():
        if torch.is_tensor(v):
            D[k] = v.to(device)
    for name in names or [n for n in MODELS if "lvsm" in D or n not in ("lvsm", "pose_lvsm")]:
        folder, fits = output / "models" / name, []
        for seed in SEEDS:
            path = folder / f"seed{seed}.pt"
            if not path.is_file():
                folder.mkdir(parents=True, exist_ok=True)
                saved = fit(name, seed, device, epochs)
                write_csv(folder / f"seed{seed}-epochs.csv", saved.pop("history"))
                atomic_save(saved, path)
            model = MODELS[name][1]().to(device)
            model.load_state_dict(torch.load(path, weights_only=True)["model"])
            fits.append(model)
        decoded = lambda rows: [[x.cpu() for x in m.decode(outputs(m, torch.tensor(rows, device=device)))] for m in fits]
        result = {split: decoded(D["candidates"][split]) for split in ("validation", "test")}
        keys = {split: [D["keys"][i] for i in D["candidates"][split]] for split in result}
        average = lambda x: x.mean(-1) if x.ndim == 2 else x
        save_scores(folder / "scores.pt", {s: (keys[s], torch.stack([average(g) for g, _ in r])) for s, r in result.items()})
        atomic_save(dict(rules=RULES, **{s: dict(keys=[D["keys"][i] for i in D["everything"][s]], classes=torch.stack(
            [level for _, level in decoded(D["everything"][s])])) for s in result}), folder / "classes.pt")
        if name.startswith("per_view"):
            atomic_save(dict(rules=RULES, **{s: dict(keys=keys[s], gains=torch.stack([g for g, _ in r])) for s, r in result.items()}),
                        folder / "view-predictions.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("prepare", "fit"))
    parser.add_argument("models", nargs="*", help=f"Default: all of {', '.join(MODELS)}")
    parser.add_argument("--features", type=Path, help="Output folder of src.features.jittered")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if unknown := set(args.models) - set(MODELS):
        parser.error(f"Unknown models: {', '.join(sorted(unknown))}")
    if args.step == "prepare":
        if (args.output / "inputs.pt").is_file():
            return print(f"{args.output / 'inputs.pt'} exists")
        return prepare(args.features, args.output)
    fit_all(args.models, args.output, args.device, args.epochs)


if __name__ == "__main__":
    main()
