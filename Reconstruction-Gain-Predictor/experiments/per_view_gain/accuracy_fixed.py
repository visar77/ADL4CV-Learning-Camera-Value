"""Tier accuracy of views_poses and mean (one seed) for given boundaries. No training: the boundaries enter neither the
HL-Gauss loss nor the checkpoint choice, so the saved models are the ones a new fit would give."""
import argparse
from pathlib import Path

import train_views as tv

import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cutoffs", type=float, nargs="+", default=[.2, .5, 1., 2.])
parser.add_argument("--seed", type=int, default=77)
args = parser.parse_args()
here = Path(__file__).resolve().parent
torch.set_num_threads(8)
tv.prepare(here / "output/inputs.pt")
cuts = torch.tensor(args.cutoffs)
level = lambda x: torch.bucketize(x, cuts, right=True)  # a gain on a boundary belongs to the upper class
percent = lambda x: f"{100 * x:.1f}"
for split in ("validation", "test"):
    rows = torch.tensor(tv.D["ranked"][split])
    for key, truth in (("average gain", tv.D["gains"][rows, None]), ("single views", tv.D["single"][rows])):
        target = level(truth)
        count = target.flatten().bincount(minlength=len(cuts) + 1)
        print(f"\n{split}, {key}: n = {count.tolist()}, commonest class {percent(count.max() / count.sum())} %")
        for name in ("views_poses", "mean"):
            arm = tv.ARMS[name]
            loss = tv.histogram(arm)
            model = tv.build(arm, len(loss.centers))
            model.load_state_dict(torch.load(here / f"output/run/{name}/seed{args.seed}.pt", weights_only=True)["model"])
            db = tv.predict(arm, model, loss, rows)
            tier = level(db.mean(1, keepdim=True) if key == "average gain" else db).expand_as(target)
            recall = [(tier[target == k] == k).float().mean() for k in range(len(count))]
            print(f"  {name:12s} top-1 {percent((tier == target).float().mean())}  within one class "
                  f"{percent(((tier - target).abs() <= 1).float().mean())}  mean over classes {percent(torch.stack(recall).mean())}"
                  f"  per class {' '.join(percent(r) for r in recall)}")
