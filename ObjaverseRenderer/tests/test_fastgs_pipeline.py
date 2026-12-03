import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fastgs_pipeline
import orchestrator
from sync_reconstruction import export_result


class FastGSPipelineTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = argparse.Namespace(retries=0, redo=False, continue_on_error=False, skip_failed_object=False)
        self.pipeline = fastgs_pipeline.FastGSPipeline(
            sys.executable, self.root, orchestrator.EVALUATOR, orchestrator.save_json, None, self.args
        )

    def test_prefetch_starts_next_object_before_training(self):
        second_started = Event()
        release_second = Event()

        def render(name):
            if name == "second":
                second_started.set()
                if not release_second.wait(5):
                    raise TimeoutError("Second view task was never released")
            return name

        with self.pipeline as pipeline:
            views = iter(pipeline.prefetch_views(["first", "second"], render))
            first, ready = next(views)
            self.assertEqual((first, ready()), ("first", "first"))
            try:
                self.assertTrue(second_started.wait(5))
            finally:
                release_second.set()
            second, ready = next(views)
            self.assertEqual((second, ready()), ("second", "second"))

    def test_interrupted_scores_resume_and_complete_receipts_export(self):
        directory = self.root / "views" / "object"
        result_path = self.root / "results/object/experiment/results.json"
        manifest = {"camera_angle_x": 1.0, "frames": [{}, {}]}
        result = {
            "object_id": "object", "experiment_id": "experiment", "dataset_path": str(directory),
            "reconstructions": {},
        }
        for name, indices in (("base", [0]), ("next-1", [0, 1])):
            model = self.root / name
            checkpoint = model / "point_cloud.ply"
            model.mkdir()
            checkpoint.write_bytes(name.encode())
            result["reconstructions"][name] = {
                "status": "complete", "iterations": 3, "train_lattice_indices": indices,
                "checkpoint_path": str(checkpoint), "reconstruction_path": str(model),
            }
        expected = {"averages": {"PSNR": 27.0, "SSIM": 0.9}, "per_view": {"00000": {"PSNR": 27.0, "SSIM": 0.9}}}
        with (
            patch("fastgs_pipeline.evaluation_fingerprint", return_value="held-out"),
            patch.object(self.pipeline.worker, "request", return_value=(["prediction"], ["reference"])),
            patch.object(self.pipeline.scorer, "score", return_value=expected),
        ):
            with self.assertRaises(InterruptedError), self.pipeline as pipeline:
                pipeline.start_object(directory, manifest)
                pipeline.submit_score(result_path, result, "base", orchestrator.run_with_retries)
                pipeline.finish_score()
                pipeline.submit_score(result_path, result, "next-1", orchestrator.run_with_retries)
                raise InterruptedError()

        saved = orchestrator.load_json(result_path)
        self.assertEqual(saved["reconstructions"]["next-1"]["evaluation_status"], "running")
        self.assertEqual(set(export_result(saved, "object", "experiment", 2, "held-out")["metrics"]), {"base"})
        resumed = fastgs_pipeline.FastGSPipeline(
            sys.executable, self.root, orchestrator.EVALUATOR, orchestrator.save_json, None, self.args
        )
        with (
            patch("fastgs_pipeline.evaluation_fingerprint", return_value="held-out"),
            patch.object(resumed.worker, "request", return_value=(["prediction"], ["reference"])) as render,
            patch.object(resumed.scorer, "score", return_value=expected),
            resumed as pipeline,
        ):
            pipeline.start_object(directory, manifest)
            for name in ("base", "next-1"):
                pipeline.submit_score(result_path, saved, name, orchestrator.run_with_retries)
            render.assert_called_once()
            self.assertEqual(render.call_args.args[1].name, "next-1")
        final = orchestrator.load_json(result_path)
        self.assertEqual(set(export_result(final, "object", "experiment", 2, "held-out")["metrics"]), {"base", "next-1"})

    def test_checkpoint_published_only_after_training_succeeds(self):
        views = self.root / "views"
        model = self.root / "reconstructions" / "base"
        global_views = views / "global_transforms"
        for split in ("train", "test"):
            orchestrator.save_json(global_views / f"transforms_{split}.json", {"camera_angle_x": 1.0, "frames": [{}]})
        expected = orchestrator.checkpoint_path(model, 3)

        def fake_train(argv, **kwargs):
            output = Path(argv[argv.index("--model-path") + 1])
            (output / "cfg_args").write_text(f"Namespace(model_path={str(output)!r})")
            checkpoint = orchestrator.checkpoint_path(output, 3)
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            self.assertFalse(expected.exists())

        def interrupted(argv, **kwargs):
            fake_train(argv, **kwargs)
            raise subprocess.CalledProcessError(1, "fake trainer")

        with (
            patch.dict(orchestrator.CONFIG, reconstructions_root=model.parent),
            patch("orchestrator.restore_bounding_box_points"),
            patch("training_fastgs.main", side_effect=interrupted),
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                orchestrator.run_training(views, model, [0], 3, None, False, pipeline=self.pipeline)
        self.assertFalse(expected.exists())
        with (
            patch.dict(orchestrator.CONFIG, reconstructions_root=model.parent),
            patch("orchestrator.restore_bounding_box_points"),
            patch("training_fastgs.main", side_effect=fake_train) as train,
        ):
            self.assertEqual(orchestrator.run_training(views, model, [0], 3, None, False, pipeline=self.pipeline), expected)
            self.assertEqual(orchestrator.run_training(views, model, [0], 3, None, False, pipeline=self.pipeline), expected)
        train.assert_called_once()
        self.assertEqual((model / "cfg_args").read_text(), f"Namespace(model_path={str(model)!r})")

    def test_worker_restarts_after_a_closed_reply_pipe(self):
        stub = self.root / "worker.py"
        stub.write_text(
            "import os, pickle, sys\n"
            "with os.fdopen(int(sys.argv[1]), 'wb') as replies:\n"
            "    while True:\n"
            "        try:\n"
            "            action, args = pickle.load(sys.stdin.buffer)\n"
            "        except EOFError:\n"
            "            break\n"
            "        if action == 'exit':\n"
            "            break\n"
            "        pickle.dump((True, os.getpid()), replies)\n"
            "        replies.flush()\n"
        )
        worker = self.pipeline.worker
        self.addCleanup(worker.close)
        with patch.object(fastgs_pipeline, "WORKER", stub):
            first = worker.request("ping")
            self.assertEqual(worker.request("ping"), first)
            with self.assertRaisesRegex(RuntimeError, "worker exit failed"):
                worker.request("exit")
            self.assertNotEqual(worker.request("ping"), first)
