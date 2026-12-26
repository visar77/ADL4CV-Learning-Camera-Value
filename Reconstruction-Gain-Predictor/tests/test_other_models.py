"""The gain-distribution loss, the image feature cache, and a short training run on random backbone weights."""
from functools import partial
from pathlib import Path
from unittest import mock
import json
import os
import subprocess
import sys
import tempfile
import unittest

from PIL import Image
import numpy as np
import torch

from src.data.image_features import cache_image_features
from src.models.classifier import CLASSES, GainTiers
from src.models.losses import BINS, GainDistributionLoss
from src.models.perceiver import MultiViewCandidatePredictor
from src.utils.file_io import PROJECT_ROOT
import train_other_models

CANDIDATES = 4


def write_dataset(root):
    generator = torch.Generator().manual_seed(0)
    lines = []
    for scene in ("a", "b", "c", "d"):
        views = []
        for i in range(2):
            path = root / f"{scene}-{i}.png"
            Image.new("RGB", (32, 32), color=(60 * i, 40 * len(lines) % 255, 90)).save(path)
            views.append(str(path))
        poses = torch.eye(4).repeat(2 + CANDIDATES, 1, 1)
        poses[:, :3, 3] = torch.randn(2 + CANDIDATES, 3, generator=generator)
        for k in range(CANDIDATES):
            gain = 0.1 + 0.3 * k + 0.07 * len(lines)
            lines.append(json.dumps({
                "scene_id": scene, "experiment_id": "e", "candidate_id": str(k), "context_image_paths": views,
                "context_poses": poses[:2].flatten(1).tolist(), "candidate_pose": poses[2 + k].flatten().tolist(),
                "context_intrinsics": [[1.07, 1.07, .5, .5]] * 2, "candidate_intrinsics": [1.07, 1.07, .5, .5],
                "psnr_gain": gain / 20, "base_psnr": 20.0, "candidate_psnr": 20.0 + gain, "source_results": "r.json"}))
    (root / "all.jsonl").write_text("\n".join(lines) + "\n")
    (root / "split.json").write_text(json.dumps({"train": ["a", "b"], "validation": ["c"], "test": ["d"]}))


class OtherModelTests(unittest.TestCase):
    def test_gain_tiers_are_dynamic_or_fixed(self):
        script = ("import torch; from src.models.classifier import CLASSES, GainTiers\n"
                  "tiers = GainTiers.fit(torch.arange(-5, 21) / 5)\n"
                  "gains = torch.tensor([-1, 0, .1, .24, .25, .5, .99, 1, 2, 9])\n"
                  "print(CLASSES, tiers.levels(gains).tolist())")

        def run(**setting):
            env = {key: value for key, value in os.environ.items() if key != "GAIN_TIERS"} | setting
            return subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)

        self.assertEqual(run(GAIN_TIERS="fixed").stdout.strip(), "5 [0, 0, 0, 0, 1, 2, 2, 3, 4, 4]")
        # The positive gains 0.2, 0.4, ..., 4.0 split at 1.0, 1.8, 2.6 and 3.4 dB.
        self.assertEqual(run().stdout.strip(), "6 [0, 0, 1, 1, 1, 1, 1, 2, 3, 5]")
        self.assertEqual(run(GAIN_TIERS="dynamic").stdout, run().stdout)
        self.assertIn("use dynamic or fixed", run(GAIN_TIERS="other").stderr)

    def test_loss_prefers_the_true_gain_and_order(self):
        cutoffs = torch.linspace(0.2, 2.0, CLASSES - 1)
        loss_fn = GainDistributionLoss(GainTiers(cutoffs, torch.zeros(CLASSES)))
        torch.testing.assert_close(loss_fn.to_tiers.sum(dim=1), torch.ones(BINS))
        gains = torch.tensor([0.05, 0.9, 1.7, 3.5])

        def logits(values):
            return -(loss_fn.centers - values[:, None]).square() / (2 * 0.12 ** 2)

        prediction = loss_fn.decode(logits(gains))
        torch.testing.assert_close(prediction.expected_gain_db, gains, atol=0.03, rtol=0)
        torch.testing.assert_close(prediction.tier, loss_fn.tiers.levels(gains))
        torch.testing.assert_close(prediction.probabilities.sum(dim=1), torch.ones(4))
        right, wrong = (loss_fn(logits(values), gains, 4) for values in (gains, gains.flip(0)))
        self.assertLess(right, wrong)
        with self.assertRaisesRegex(ValueError, "tier limits"):
            GainDistributionLoss(loss_fn.tiers, max_gain=1.0)

    def test_training_saves_a_loadable_model_and_reuses_the_features(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(train_other_models, "DEFAULT_IMAGE_SIZE", 64), \
                mock.patch.object(train_other_models, "MultiViewCandidatePredictor",
                                  partial(MultiViewCandidatePredictor, pretrained_backbone=False)), \
                mock.patch("builtins.print"):
            root = Path(directory)
            write_dataset(root)
            command = ["--dataset", str(root / "all.jsonl"), "--split-file", str(root / "split.json"),
                       "--backbone", "convnext_tiny", "--pool-factor", "1", "--dim", "32", "--depth", "1",
                       "--epochs", "2", "--batch-size", "8", "--device", "cpu"]
            result = train_other_models.main([*command, "--output", str(root / "run")])
            self.assertEqual(result["test"]["samples"], CANDIDATES)
            self.assertEqual(len(result["history"]), 2)
            saved = torch.load(root / "run/model.pt", weights_only=True)
            model = MultiViewCandidatePredictor(saved["K"], **saved["config"], pretrained_backbone=False)
            model.load_state_dict(saved["model"])
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):  # Never overwrite a finished run.
                train_other_models.main([*command, "--output", str(root / "run")])

            folder = root / "features-convnext_tiny-s32"
            before = (folder / "features.npy").stat().st_mtime_ns
            image = root / "a-1.png"
            features, rows = cache_image_features(model.backbone, [image], folder, 64, "cpu")
            self.assertEqual(rows[image], 1)
            with Image.open(image) as source:
                pixels = torch.from_numpy(np.array(source.resize((64, 64)))).permute(2, 0, 1)
            expected = model.backbone(pixels[None, None].float() / 255)[0, 0]
            torch.testing.assert_close(torch.from_numpy(features[1].copy()).float(), expected, atol=2e-3, rtol=2e-3)
            with self.assertRaisesRegex(ValueError, "missing 1 of 1"):
                cache_image_features(model.backbone, [root / "new.png"], folder, 64, "cpu")
            self.assertEqual((folder / "features.npy").stat().st_mtime_ns, before)


if __name__ == "__main__":
    unittest.main()
