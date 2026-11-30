from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import contextlib
import io
import json
import unittest

import torch

import evaluate
from lvsm_features import FeatureStore, extract_features
from predict import GainEstimator, predict_request
from src.data.records import signed_gains
from src.data.splits import load_actions, object_splits
from src.models.classifier import GainTiers, classification_loss
from src.utils.checkpoints import load_run
from src.utils.scoring import classify
from tests.test_research_pipeline import TinyBackbone, example
from train import main as train


class ClassifierWorkflowTests(unittest.TestCase):
    def test_losses_share_logits_and_ordinal_bce_matches_cumulative_probabilities(self):
        logits = torch.linspace(-2., 2., 22).reshape(2, 11).requires_grad_()
        levels = torch.tensor([0, 10])
        probabilities = logits.softmax(1)
        survival = 1 - probabilities.cumsum(1)[:, :-1]
        target = (levels[:, None] > torch.arange(10)).float()
        expected = torch.nn.functional.binary_cross_entropy(survival, target)
        torch.testing.assert_close(classification_loss(logits, levels, "ordinal-bce"), expected)
        for loss in ("softmax-ce", "ordinal-bce"):
            objective = classification_loss(logits, levels, loss)
            self.assertTrue(torch.autograd.grad(objective, logits)[0].isfinite().all())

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

            for kind, loss in (("lvsm", "softmax-ce"), ("lvsm", "ordinal-bce"), ("pose-only", "softmax-ce")):
                with self.subTest(kind=kind, loss=loss):
                    output = root / f"{kind}-{loss}.pt"
                    args = ["--dataset", str(manifest), "--views-root", str(views), "--split-file", str(split_file),
                            "--output", str(output), "--model", kind, "--loss", loss, "--device", "cpu", "--epochs", "2"]
                    if kind == "lvsm":
                        args += ["--features", str(cache)]
                    else:
                        for image in views.glob("*/view0.png"):
                            image.unlink()
                    train(args)
                    report = evaluate.main(["--checkpoint", str(output), "--device", "cpu"])
                    self.assertEqual(report["samples"], 13)
                    config, model = load_run(output, "cpu")
                    torch.testing.assert_close(config["db_cutoffs"], tiers.cutoffs, rtol=0, atol=0)
                    torch.testing.assert_close(config["db_representatives"], tiers.representatives, rtol=0, atol=0)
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
                    self.assertEqual(result.probabilities.shape, (13, 11))
                    torch.testing.assert_close(result.probabilities.sum(1), torch.ones(13))
