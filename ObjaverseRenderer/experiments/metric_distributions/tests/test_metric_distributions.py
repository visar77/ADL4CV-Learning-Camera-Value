import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_metric_distributions import correlation, load_data, summary
import numpy as np


class MetricDistributionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / "results" / "object" / "custom-context" / "results.json"
        self.path.parent.mkdir(parents=True)
        self.data = {
            "reconstructions": {
                "base": {"iterations": 30000, "train_lattice_indices": [1, 2]},
                "random-1": {"iterations": 3000, "train_lattice_indices": [1, 2, 3]},
                "blindspot-1": {"iterations": 3000, "train_lattice_indices": [2, 1, 3]},
                "redundancy-1": {"train_lattice_indices": [1, 2]},
            },
            "metrics": {
                "base": {"averages": {"PSNR": 20., "SSIM": .8, "LPIPS": .2}},
                "random-1": {"averages": {"PSNR": 18., "SSIM": .75, "LPIPS": .3}},
                "blindspot-1": {"averages": {"PSNR": 20., "SSIM": .85, "LPIPS": .1}},
            },
        }

    def load(self):
        self.path.write_text(json.dumps(self.data))
        return load_data([self.root])

    def test_signed_gains_and_repeat_aggregation_preserve_observations(self):
        rows, observations, bases, coverage, sources, excluded = self.load()
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(observations), 2)
        self.assertEqual(len(bases), 1)
        self.assertEqual(rows[0]["observations"], 2)
        self.assertEqual(rows[0]["PSNR"], 19.)
        self.assertEqual(rows[0]["gain_PSNR"], -1.)
        self.assertAlmostEqual(rows[0]["gain_SSIM"], 0.)
        self.assertAlmostEqual(rows[0]["gain_LPIPS"], 0.)
        bad = next(r for r in observations if r["candidate"] == "random-1")
        self.assertAlmostEqual(bad["gain_LPIPS"], -.1)
        self.assertEqual(excluded["redundancy_controls"], 1)
        self.assertTrue(coverage[0]["has_candidate_metrics"])
        self.assertEqual(len(sources[0]["sha256"]), 64)

    def test_failed_context_and_reconstruction_only_input_are_reported(self):
        failed = self.path.parent.parent / "failed" / "results.json"
        failed.parent.mkdir()
        failed.write_text(json.dumps({"reconstructions": {"base": {"status": "failed"}},
                                      "skip_reason": "Base failed"}))
        empty = self.root / "reconstructions" / "other-object" / "experiment" / "base"
        empty.mkdir(parents=True)
        _, _, _, coverage, _, _ = self.load()
        missing = [r for r in coverage if not r["has_candidate_metrics"]]
        self.assertEqual(len(missing), 2)
        self.assertIn("Base failed", [r["missing_reason"] for r in missing])

    def test_reject_nonfinite_values_and_wrong_candidate_set(self):
        original = copy.deepcopy(self.data)
        self.data["metrics"]["random-1"]["averages"]["LPIPS"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            self.load()
        self.data = original
        self.data["reconstructions"]["random-1"]["train_lattice_indices"] = [1, 3, 4]
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.load()

    def test_reject_different_held_out_data(self):
        self.data["metrics_provenance"] = {"base": {"test_data_sha256": "a"},
                                           "random-1": {"test_data_sha256": "b"}}
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.load()

    def test_duplicate_inputs_are_discovered_once_but_distinct_runs_rejected(self):
        self.load()
        rows, *_ = load_data([self.root, self.root])
        self.assertEqual(len(rows), 1)
        duplicate = self.root / "another-run" / "object" / "custom-context" / "results.json"
        duplicate.parent.mkdir(parents=True)
        duplicate.write_text(self.path.read_text())
        with self.assertRaisesRegex(ValueError, "Repeated context"):
            load_data([self.path, duplicate])

    def test_summary_and_rank_correlation_with_ties(self):
        rows, *_ = self.load()
        stats = summary(rows)
        self.assertEqual(stats["gain_PSNR"]["worsened"], 1)
        self.assertEqual(stats["PSNR"]["std_population"], 0.)
        mat = correlation(np.array([[1, 3, 7], [2, 2, 7], [2, 2, 7], [3, 1, 7]]))
        self.assertAlmostEqual(mat[0, 1], -1.)
        self.assertTrue(np.isnan(mat[0, 2]))


if __name__ == "__main__":
    unittest.main()
