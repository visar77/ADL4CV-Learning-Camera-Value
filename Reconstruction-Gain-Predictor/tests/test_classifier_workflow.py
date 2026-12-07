from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import contextlib
import io
import json
import unittest

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import evaluate
from lvsm_features import FeatureStore, extract_features
from predict import GainEstimator, predict_request
from src.data.records import signed_gains
from src.data.splits import load_actions, object_splits
from src.models.classifier import CLASSES, GainTiers, classification_loss, decode_probabilities
from src.utils.checkpoints import load_run
from src.utils.scoring import classification_metrics, classifier_inputs, classify
from tests.test_research_pipeline import TinyBackbone, example
from train import main as train


class ClassifierWorkflowTests(unittest.TestCase):
    def test_top3_uses_probability_rank_and_within_one_uses_tier_distance(self):
        logits = torch.tensor([
            [0., 0., 3., 0., 0., 0., 0., 1., 2., 0., 0.],
            [2., 0., 0., 0., 1., 4., 0., 0., 0., 3., 0.],
            [0., 1., 1., 1., 0., 0., 0., 0., 3., 0., 0.],
        ])
        tiers = torch.tensor([8, 4, 1])
        with patch("src.models.classifier.CLASSES", 11), TemporaryDirectory() as directory:
            prediction = decode_probabilities(logits, torch.arange(11, dtype=logits.dtype))
            samples = [example(Path(directory), candidate=i) for i in range(len(tiers))]
            report = classification_metrics(samples, prediction, tiers.float(), tiers)
        self.assertAlmostEqual(report["top3_accuracy"], 2 / 3)
        self.assertAlmostEqual(report["within_one"], 1 / 3)

    def test_losses_share_logits_and_ordinal_bce_matches_cumulative_probabilities(self):
        logits = torch.linspace(-2., 2., 2 * CLASSES).reshape(2, CLASSES).requires_grad_()
        levels = torch.tensor([0, CLASSES - 1])
        probabilities = logits.softmax(1)
        survival = 1 - probabilities.cumsum(1)[:, :-1]
        target = (levels[:, None] > torch.arange(CLASSES - 1)).float()
        expected = torch.nn.functional.binary_cross_entropy(survival, target)
        torch.testing.assert_close(classification_loss(logits, levels, "ordinal-bce"), expected)
        for loss in ("softmax-ce", "ordinal-bce"):
            objective = classification_loss(logits, levels, loss)
            self.assertTrue(torch.autograd.grad(objective, logits)[0].isfinite().all())

        for smoothing in (0.0, 0.2, 1.0):
            targets = (1 - smoothing) * torch.nn.functional.one_hot(levels, CLASSES) + smoothing / CLASSES
            expected_ce = -(targets * logits.log_softmax(1)).sum(1).mean()
            expected_bce = torch.nn.functional.binary_cross_entropy(survival, 1 - targets.cumsum(1)[:, :-1])
            for loss, expected in (("softmax-ce", expected_ce), ("ordinal-bce", expected_bce)):
                with self.subTest(loss=loss, smoothing=smoothing):
                    objective = classification_loss(logits, levels, loss, label_smoothing=smoothing)
                    torch.testing.assert_close(objective, expected)

    def test_active_training_evaluation_and_prediction_with_relocated_views(self):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            views = root / "views"
            rows = []
            scene_names = ("train-object", "validation-object", "test-object")
            for scene in scene_names:
                (views / scene).mkdir(parents=True)
                for candidate in range(13):
                    gain = (candidate - .5) * (.01 if scene == scene_names[0] else .03)
                    sample = replace(example(views / scene, candidate=candidate, gain=gain), scene_id=scene)
                    row = sample.to_json()
                    row.update(context_image_paths=[f"../../../views/{scene}/view0.png"], path_base="manifest",
                               metric="PSNR", base_metric=sample.base_psnr, candidate_metric=sample.candidate_psnr)
                    rows.append(row)
            rows.append({**rows[0], "candidate_id": "control", "label_kind": "redundancy_control"})
            manifest = root / "export/data.jsonl"
            manifest.parent.mkdir()
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            samples = load_actions(manifest, views)
            self.assertEqual(len(samples), 39)
            split_file = root / "split.json"
            split_file.write_text(json.dumps(dict(zip(("train", "validation", "test"), [[s] for s in scene_names]))))
            groups, _ = object_splits(samples, 77, split_file)
            fit_gains = signed_gains(samples)[groups["train"]]
            tiers = GainTiers.fit(fit_gains)
            self.assertEqual(tiers.levels(fit_gains)[0].item(), 0)
            cache = extract_features(samples, root / "cache", TinyBackbone, {"name": "lvsm", "latent_tokens": 4},
                                     image_size=8, device="cpu")
            embeddings = FeatureStore(cache).matrix(samples)

            for kind, loss, smoothing, batch_size in (("lvsm", "softmax-ce", .1, 5),
                                                     ("lvsm", "ordinal-bce", .2, 1),
                                                     ("pose-only", "softmax-ce", 0.0, None)):
                with self.subTest(kind=kind, loss=loss):
                    output = root / f"{kind}-{loss}.pt"
                    args = ["--dataset", str(manifest), "--views-root", str(views), "--split-file", str(split_file),
                            "--output", str(output), "--model", kind, "--loss", loss, "--device", "cpu", "--epochs", "2"]
                    if smoothing:
                        args += ["--label-smoothing", str(smoothing)]
                    if batch_size is not None:
                        args += ["--batch-size", str(batch_size)]
                    if kind == "lvsm":
                        args += ["--features", str(cache)]
                    else:
                        for image in views.glob("*/view0.png"):
                            image.unlink()
                    with patch("train.classification_loss", wraps=classification_loss) as loss_calls, \
                            patch.dict("train.SCHEDULER_OPTIONS", {"patience": 0, "threshold_mode": "abs",
                                                                  "threshold": 10.0}), \
                            contextlib.redirect_stdout(io.StringIO()) as log:
                        train(args)
                    header, end = json.JSONDecoder().raw_decode(log.getvalue())
                    self.assertTrue(log.getvalue()[end:].lstrip().startswith("epoch=1 "))
                    run_config = header["run_config"]
                    self.assertEqual(run_config["split_objects"]["validation"], [scene_names[1]])
                    self.assertEqual(run_config["paths"]["dataset_path"], str(manifest))
                    report = evaluate.main(["--checkpoint", str(output), "--device", "cpu"])
                    self.assertEqual(report["samples"], 13)
                    config, model = load_run(output, "cpu")
                    torch.testing.assert_close(config["db_cutoffs"], tiers.cutoffs, rtol=0, atol=0)
                    torch.testing.assert_close(config["db_representatives"], tiers.representatives, rtol=0, atol=0)
                    val_indices = groups["validation"]
                    if kind == "lvsm":
                        val_inputs = (embeddings[val_indices] - config["input_mean"]) / config["input_std"]
                    else:
                        val_inputs = classifier_inputs(samples)[val_indices]
                    val_levels = tiers.levels(signed_gains([samples[i] for i in val_indices]))
                    with torch.inference_mode():
                        expected_loss = classification_loss(
                            model(val_inputs), val_levels, loss, label_smoothing=smoothing,
                        ).item()
                    self.assertEqual(config["loss"], loss)
                    self.assertEqual(config["label_smoothing"], smoothing)
                    self.assertEqual(run_config["hyperparameters"], json.loads(json.dumps(config["hyperparameters"])))
                    self.assertEqual(run_config["hyperparameters"]["architecture"], str(model))
                    effective_size = batch_size or len(groups["train"])
                    full_batches, remainder = divmod(len(groups["train"]), effective_size)
                    train_batches = [effective_size] * full_batches
                    if remainder:
                        train_batches.append(remainder)
                    self.assertEqual([len(call.args[1]) for call in loss_calls.call_args_list],
                                     (train_batches + [len(groups["validation"])]) * config["epochs_run"])
                    self.assertEqual(config["hyperparameters"]["train_batch_size"], effective_size)
                    self.assertEqual(config["optimizer_steps"], len(train_batches) * config["epochs_run"])
                    self.assertAlmostEqual(config["validation_loss"], expected_loss, places=6)
                    event_dir = Path(run_config["paths"]["tensorboard"])
                    self.assertEqual(event_dir.parent, output.parent / "tensorboard")
                    events = EventAccumulator(str(event_dir)).Reload()
                    train_losses = events.Scalars("loss/train")
                    val_losses = events.Scalars("loss/validation")
                    learning_rates = events.Scalars("scheduler/learning_rate")
                    self.assertEqual([event.step for event in train_losses], [1, 2])
                    self.assertEqual([event.step for event in val_losses], [1, 2])
                    self.assertAlmostEqual(val_losses[config["best_epoch"] - 1].value, expected_loss, places=6)
                    self.assertEqual([event.step for event in learning_rates], [0, 1, 2])
                    for event, expected_lr in zip(learning_rates, [.003, .003, .0015]):
                        self.assertAlmostEqual(event.value, expected_lr)
                    estimator = GainEstimator(output, device="cpu", candidate_batch_size=3)
                    indices = groups["test"]
                    held_out = [samples[i] for i in indices]
                    first = held_out[0]
                    backbone = TinyBackbone()
                    backbone.compute_precision = "fp32"
                    with patch("predict.load_frozen_backbone", return_value=backbone) as load:
                        result = estimator.predict_distribution(
                            first.image_paths if kind == "lvsm" else None, first.context_poses,
                            [s.candidate_pose for s in held_out], context_intrinsics=first.context_intrinsics,
                            candidate_intrinsics=first.candidate_intrinsics, camera_convention="opencv",
                        )
                        if kind == "lvsm":
                            load.assert_called_once()
                            torch.testing.assert_close(config["input_mean"], embeddings[groups["train"]].mean(0))
                            torch.testing.assert_close(result.probabilities,
                                                       classify(model, embeddings[indices], config).probabilities)
                        else:
                            load.assert_not_called()
                            request = root / "request.json"
                            request.write_text(json.dumps({
                                "camera_convention": "opencv", "context": [{"pose": first.context_poses[0]}],
                                "candidates": [{"id": s.candidate_id, "pose": s.candidate_pose} for s in held_out],
                            }))
                            ranked = predict_request(estimator, request)
                            self.assertEqual([r["expected_tier"] for r in ranked],
                                             sorted(result.expected_tier.tolist(), reverse=True))
                    self.assertEqual(result.probabilities.shape, (13, CLASSES))
                    torch.testing.assert_close(result.probabilities.sum(1), torch.ones(13))
