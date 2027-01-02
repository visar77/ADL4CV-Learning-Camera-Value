"""Class metrics of every model with six-class predictions, on the classes of src/data/gain_rules.py.

  python -m baselines.classes        needs <OUTPUT>/<model>/classes.pt; writes <OUTPUT>/comparison/classes.csv

top1_all counts the redundant views, top1_candidates only the reconstructed candidates, balanced is the mean recall of the
six classes. Redundant views are trivial to spot, so compare models on the candidates first. Samples count equally.
"""
import torch

from baselines.data import OUTPUT, SPLITS, load_labelled
from baselines.ranking import write_csv
from src.data.gain_rules import CLASSES, CLASS_NAMES, RULES, classes
from src.data.records import sample_key


def metrics(predicted, target):
    """Accuracies in percent for [runs, samples] predicted classes, averaged over the runs."""
    hit = (predicted == target).float().mean(0) * 100
    recall = [float(hit[target == k].mean()) for k in range(CLASSES)]
    return dict(top1_candidates=float(hit[target > 0].mean()), top1_all=float(hit.mean()), balanced=sum(recall) / CLASSES,
                **dict(zip(CLASS_NAMES, recall)))


def main():
    samples, indices, _, gains = load_labelled()
    rows = []
    for split in SPLITS:
        keys, target = [sample_key(samples[i]) for i in indices[split]], classes(gains[indices[split]])
        frequent = torch.bincount(target[target > 0]).argmax()
        rows.append(dict(split=split, model="most frequent class", **metrics(frequent.expand(1, len(target)), target)))
        for path in sorted(OUTPUT.glob("*/classes.pt")):
            saved = torch.load(path, weights_only=True)
            if saved["rules"] != RULES:
                raise ValueError(f"{path} was made under other label rules.")
            place = {k: j for j, k in enumerate(saved[split]["keys"])}
            predicted = saved[split]["classes"][:, [place[k] for k in keys]]
            rows.append(dict(split=split, model=path.parent.name, **metrics(predicted, target)))
    (OUTPUT / "comparison").mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "comparison/classes.csv", rows)
    for r in sorted(rows, key=lambda r: (r["split"], -r["top1_candidates"])):
        print(f"{r['split']:11s}{r['model']:22s}" + " ".join(f"{k} {v:.1f} " for k, v in r.items() if k not in ("split", "model")))


if __name__ == "__main__":
    main()
