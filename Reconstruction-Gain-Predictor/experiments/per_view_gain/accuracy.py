"""Tier accuracy of views_poses on single views and on the average gain, dynamic boundaries fitted on training gains."""
from pathlib import Path

import train_views as tv

import torch

import run
from src.models.classifier import GainTiers

here = Path(__file__).resolve().parent
torch.set_num_threads(8)
tv.prepare(here / "output/inputs.pt")
train = torch.tensor(tv.D["ranked"]["train"])
cuts = {"single views": GainTiers.fit(tv.D["single"][train].flatten()).cutoffs.float(),
        "average gain": GainTiers.fit(tv.D["gains"][train]).cutoffs.float()}
print({k: [round(c, 3) for c in v.tolist()] for k, v in cuts.items()})
for split in ("validation", "test"):
    rows = torch.tensor(tv.D["ranked"][split])
    truth = {"single views": tv.D["single"][rows], "average gain": tv.D["gains"][rows, None]}
    level = {k: torch.bucketize(v, cuts[k]) for k, v in truth.items()}
    for name in ("views_poses", "mean"):
        arm = tv.ARMS[name]
        loss = tv.histogram(arm)
        model = tv.build(arm, len(loss.centers)).eval()
        out = {}
        for seed in run.SEEDS:
            model.load_state_dict(torch.load(here / f"output/run/{name}/seed{seed}.pt", weights_only=True)["model"])
            with torch.no_grad():
                scores = torch.cat([tv.outputs(arm, model, part) for part in rows.split(1024)])
            db = loss.predict_db(scores)
            for key, target in level.items():
                point = db.mean(1, keepdim=True) if key == "average gain" else db
                out.setdefault(f"{key}, predicted dB", []).append((torch.bucketize(point, cuts[key]).expand_as(target) == target).float().mean())
                if key == "single views" or not arm.single:  # tier probabilities exist only for what the arm outputs
                    p = scores.softmax(-1) @ loss.tier_matrix(cuts[key])
                    top = p.topk(2, -1).indices.expand(*target.shape, 2)
                    out.setdefault(f"{key}, most likely tier", []).append((top[..., 0] == target).float().mean())
                    out.setdefault(f"{key}, top-2", []).append((top == target[..., None]).any(-1).float().mean())
        for k, v in out.items():
            print(f"{split:11s}{name:12s}{k:32s}{100 * torch.stack(v).mean():.1f} %  (seeds {', '.join(f'{100 * x:.1f}' for x in v)})")
    for key, target in level.items():
        common = torch.bucketize(tv.D["single" if key == "single views" else "gains"][train], cuts[key]).flatten().bincount().argmax()
        print(f"{split:11s}{'-':12s}{key + ', always the commonest tier':46s}{100 * (target == common).float().mean():.1f} %")
