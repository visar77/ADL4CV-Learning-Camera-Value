"""Aggregate out-of-fold metrics and verify the saved study's split boundaries."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
import argparse
import csv
import gzip
import json
import math


HERE = Path(__file__).resolve().parent
GEOMETRY_MODELS = {"view_count", "geometry_ridge", "geometry_mlp", "pose_only"}
LVSM_MODELS = {"lvsm_ridge", "lvsm_mlp", "lvsm_coverage", "lvsm_pose", "lvsm_coverage_rank"}


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def grouped(rows, *keys):
    values = defaultdict(list)
    for row in rows:
        values[tuple(row[key] for key in keys)].append(row)
    return values


def action_id(row):
    return "\x1f".join(row[k] for k in ("scene", "experiment", "action"))


def primary_metrics(actions, contexts, model):
    actual = [float(x["actual_db"]) for x in actions]
    scores = [float(x["score"]) for x in actions]
    output = {"actions": len(actual)}
    if model != "novelty":
        errors = [prediction - target for target, prediction in zip(actual, scores)]
        center = mean(actual)
        variance = sum((value - center)**2 for value in actual)
        output.update(mae_db=mean(map(abs, errors)), rmse_db=math.sqrt(mean(e**2 for e in errors)),
                      bias_db=mean(errors), r2=1 - sum(e**2 for e in errors) / variance if variance else None)
    eligible = [x for x in contexts if int(x["candidates"]) >= 2]
    output["ranking_context_folds"] = len(eligible)
    if not eligible:
        return output
    by_scene = grouped(eligible, "scene")
    for dst, src in [
        ("pairwise_accuracy", "pairwise_accuracy"), ("regret_db", "regret"),
        ("selected_gain_db", "selected_gain"), ("oracle_gain_db", "oracle_gain"),
        ("random_gain_db", "random_gain"),
    ]:
        scene_scores = [[float(x[src]) for x in rows if x[src] != ""] for rows in by_scene.values()]
        scene_means = [mean(values) for values in scene_scores if values]
        output[dst] = mean(scene_means) if scene_means else None
    output["gain_over_random_db"] = output["selected_gain_db"] - output["random_gain_db"]
    return output


def make_family_rows(folds, actions, contexts):
    selections = {}
    for (scope, protocol, fold), rows in grouped(folds, "scope", "protocol", "fold").items():
        for name, candidates in (("geometry_validation_best", GEOMETRY_MODELS),
                                 ("lvsm_validation_best", LVSM_MODELS)):
            eligible = [row for row in rows if row["model"] in candidates]
            if not eligible:
                continue
            best = min(eligible, key=lambda row: float(row["validation_mse"]))
            selections[scope, protocol, fold, best["model"]] = name
    for rows in (folds, actions, contexts):
        additions = []
        for row in rows:
            key = tuple(row[k] for k in ("scope", "protocol", "fold", "model"))
            if key in selections:
                additions.append({**row, "model": selections[key], "selected_family_member": row["model"]})
        rows.extend(additions)
    return selections


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def score_slate(slate):
    values = [(float(x["actual_db"]), float(x["score"])) for x in slate]
    maximum_score = max(score for _, score in values)
    picked = mean(gain for gain, score in values
                  if abs(score - maximum_score) <= 1e-9 + 1e-7 * abs(maximum_score))
    oracle = max(gain for gain, _ in values)
    pairs = []
    for (a, score_a), (b, score_b) in combinations(values, 2):
        if abs(a - b) > 1e-9:
            delta_score = score_a - score_b
            pairs.append(.5 if abs(delta_score) <= 1e-9 else float((a - b) * delta_score > 0))
    return {"scene": slate[0]["scene"], "candidates": len(slate), "selected_gain": picked,
            "oracle_gain": oracle, "regret": oracle - picked,
            "random_gain": mean(gain for gain, _ in values),
            "pairwise_accuracy": mean(pairs) if pairs else ""}


def check_ranking(actions, context_rows):
    groups = grouped(actions, "scene", "experiment")
    assert len(groups) == len(context_rows)
    for row in context_rows:
        score = score_slate(groups[row["scene"], row["experiment"]])
        assert score["candidates"] == int(row["candidates"])
        assert math.isclose(score["regret"], float(row["regret"]), abs_tol=1e-9)
        if score["pairwise_accuracy"] == "":
            assert not row["pairwise_accuracy"]
        else:
            assert math.isclose(score["pairwise_accuracy"], float(row["pairwise_accuracy"]), abs_tol=1e-9)


def unseen_query_rgb_subsets(output, actions):
    """Re-score queries whose image never appeared as context during fit or model selection."""
    records = [json.loads(line) for line in (output / "actions.jsonl").read_text().splitlines()]
    context_images = {
        "\x1f".join(row[key] for key in ("scene_id", "experiment_id", "candidate_id")): {
            (row["scene_id"], int(Path(path).stem)) for path in row["context_image_paths"]
        } for row in records
    }
    split_plans = json.loads((output / "splits.json").read_text())
    seen = {}
    for scope, protocols in split_plans.items():
        for fold, plan in enumerate(protocols["views"]):
            ids = plan["sample_ids"]
            seen[scope, str(fold)] = set().union(*(context_images[i] for i in ids["train"] + ids["validation"]))
    eligible = [row for row in actions if row["protocol"] == "views"
                and (row["scene"], int(row["candidate_index"])) not in seen[row["scope"], row["fold"]]]
    results = []
    for (scope, model), rows in grouped(eligible, "scope", "model").items():
        slates = [score_slate(x) for x in grouped(rows, "fold", "scene", "experiment").values()]
        results.append({"scope": scope, "model": model, **primary_metrics(rows, slates, model)})
    return results


def validate(output, folds, actions, contexts):
    splits = json.loads((output / "splits.json").read_text())
    settings = json.loads((output / "settings.json").read_text())
    subsets = grouped(actions, "scope", "protocol", "fold", "model")
    context_subsets = grouped(contexts, "scope", "protocol", "fold", "model")
    totals = {}
    for scope, protocols in splits.items():
        totals[scope] = {}
        for protocol, plans in protocols.items():
            seen = []
            for plan in plans:
                train, val, test = (set(plan["sample_ids"][p]) for p in ("train", "validation", "test"))
                assert not (train & val or train & test or val & test)
                seen.extend(test)
                if protocol == "views":
                    assert plan["test_actions_with_candidate_as_train_candidate"] == 0
                else:
                    assert plan["test_contexts_shared_with_train"] == 0
                if protocol == "experiments":
                    assert plan["test_actions_with_experiment_seen_in_train"] == 0
                if protocol == "scenes":
                    assert plan["test_actions_with_scene_seen_in_train"] == plan["test_context_images_shared_with_train"] == 0
            assert len(seen) == len(set(seen)) == settings["label_stats"][scope]["actions"]
            totals[scope][protocol] = {
                "folds": len(plans),
                **{field: sum(plan[field] for plan in plans) for field in plans[0]
                   if field.startswith("test_")},
            }
    for row in folds:
        scope, protocol, fold, model = (row[k] for k in ("scope", "protocol", "fold", "model"))
        test = splits[scope][protocol][int(fold)]["sample_ids"]["test"]
        pred = subsets[scope, protocol, fold, model]
        assert {action_id(x) for x in pred} == set(test) and len(pred) == len(test)
        assert all(math.isfinite(float(x["score"])) for x in pred)
        slate_metrics = context_subsets[scope, protocol, fold, model]
        check_ranking(pred, slate_metrics)
        summary = primary_metrics(pred, slate_metrics, model)
        for metric in ("mae_db", "rmse_db", "regret_db", "pairwise_accuracy"):
            if row[metric]:
                assert math.isclose(float(row[metric]), summary[metric], abs_tol=1e-9)
    return totals


def summarize(output):
    folds = read_csv(output / "fold_metrics.csv")
    actions = read_csv(output / "predictions.csv.gz")
    contexts = read_csv(output / "context_metrics.csv.gz")
    totals = validate(output, folds, actions, contexts)
    selections = make_family_rows(folds, actions, contexts)
    rows = []
    scenes = []
    all_folds = grouped(folds, "scope", "protocol", "model")
    all_contexts = grouped(contexts, "scope", "protocol", "model")
    for (scope, protocol, model), prediction in grouped(actions, "scope", "protocol", "model").items():
        metadata = {"scope": scope, "protocol": protocol, "model": model}
        test_contexts = all_contexts[scope, protocol, model]
        scores = primary_metrics(prediction, test_contexts, model)
        baseline = {x["fold"]: x for x in all_folds[scope, protocol, "geometry_validation_best"]}
        models = all_folds[scope, protocol, model]
        scores["folds"] = len(models)
        for metric in ("mae_db", "regret_db"):
            differences = [float(row[metric]) - float(baseline[row["fold"]][metric])
                           for row in models if row[metric] and baseline[row["fold"]][metric]]
            if differences:
                scores[f"folds_better_than_tuned_geometry_{metric}"] = sum(x < -1e-9 for x in differences)
                scores[f"fold_delta_vs_tuned_geometry_{metric}"] = ";".join(f"{x:.6f}" for x in differences)
        rows.append({**metadata, **scores})
        per_scene_contexts = grouped(test_contexts, "scene")
        for (scene,), samples in grouped(prediction, "scene").items():
            scores = primary_metrics(samples, per_scene_contexts[scene,], model)
            scenes.append({**metadata, "scene": scene, **scores})
    write_csv(output / "summary.csv", rows)
    write_csv(output / "per_scene_metrics.csv", scenes)
    write_csv(output / "unseen_query_rgb_metrics.csv", unseen_query_rgb_subsets(output, actions))
    (output / "validation.json").write_text(json.dumps({
        "splits_and_out_of_fold_metrics_verified": True,
        "aggregate_overlap_audit": totals,
        "family_selection_counts": dict(Counter(selections.values())),
        "family_selection_by_fold": [
            {"scope": scope, "protocol": protocol, "fold": int(fold), "family": family, "model": model}
            for (scope, protocol, fold, model), family in selections.items()
        ],
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    summarize(parser.parse_args().output)
