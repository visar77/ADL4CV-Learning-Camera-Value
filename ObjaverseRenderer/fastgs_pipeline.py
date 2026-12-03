"""Bounded CPU view rendering and scoring around a single FastGS GPU lane."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

from evaluate_metrics import (
    LEGACY_EVALUATOR_SHA256,
    METRICS_SCRIPT,
    copy_redundancy_metrics,
    evaluation_fingerprint,
    has_metrics_for_iteration,
)
from gaussian_initialization import sha256


WORKER = Path(__file__).with_name("fastgs_worker.py")
CPU_RENDER_THREADS = 6
SCORE_QUEUE_SIZE = 2
FASTGS_ENV = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}


class ScoreFailure(RuntimeError):
    """An asynchronous score failed and the run should stop."""


class CudaWorker:
    def __init__(self, python, fastgs_dir):
        self.python = python
        self.fastgs_dir = fastgs_dir
        self.process = None

    def start(self):
        reader, writer = os.pipe()
        try:
            self.process = subprocess.Popen(
                [self.python, "-u", str(WORKER), str(writer)],
                cwd=self.fastgs_dir,
                env=FASTGS_ENV,
                stdin=subprocess.PIPE,
                pass_fds=(writer,),
            )
        except BaseException:
            os.close(reader)
            raise
        finally:
            os.close(writer)
        self.replies = os.fdopen(reader, "rb")

    def request(self, action, *args):
        if self.process is None:
            self.start()
        try:
            pickle.dump((action, args), self.process.stdin, protocol=pickle.HIGHEST_PROTOCOL)
            self.process.stdin.flush()
            ok, value = pickle.load(self.replies)
            if not ok:
                raise RuntimeError(value)
            return value
        except (OSError, EOFError, pickle.UnpicklingError, RuntimeError) as error:
            self.close()
            raise RuntimeError(f"FastGS worker {action} failed: {error}") from error

    def close(self):
        if self.process is None:
            return
        try:
            self.replies.close()
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        finally:
            self.process = None


class CpuScorer:
    def __init__(self, fastgs_dir):
        self.fastgs_dir = fastgs_dir
        self.references = None

    def score(self, predictions, references):
        import torch

        if self.references is None:
            sys.path.insert(0, str(self.fastgs_dir))
            torch.set_num_threads(2)
        from utils.image_utils import psnr
        from utils.loss_utils import ssim

        if not references or len(predictions) != len(references):
            raise ValueError("Held-out prediction and reference counts differ")
        with torch.no_grad():
            if references is not self.references:
                self.ground_truth = [self.image_tensor(image, torch) for image in references]
                self.references = references
            per_view = {}
            for index, (prediction, truth) in enumerate(zip(predictions, self.ground_truth)):
                image = self.image_tensor(prediction, torch)
                per_view[f"{index:05d}"] = {"PSNR": psnr(image, truth).item(), "SSIM": ssim(image, truth).item()}
            averages = {
                name: torch.tensor([scores[name] for scores in per_view.values()]).mean().item()
                for name in ("PSNR", "SSIM")
            }
        return {"averages": averages, "per_view": per_view}

    @staticmethod
    def image_tensor(image, torch):
        return torch.from_numpy(image).unsqueeze(0).to(dtype=torch.float32).div_(255)


class FastGSPipeline:
    def __init__(self, python, fastgs_dir, evaluator, save_json, skips, args):
        self.worker = CudaWorker(python, fastgs_dir)
        self.scorer = CpuScorer(fastgs_dir)
        self.skips = skips
        self.args = args
        self.save_json = save_json
        self.pending = deque()
        self.failed_objects = set()
        self.view_wait_seconds = 0.0
        self.score_wait_seconds = 0.0
        self.stack = ExitStack()
        self.legacy_digest = hashlib.sha256((sha256(evaluator) + sha256(METRICS_SCRIPT)).encode()).hexdigest()
        self.digest = hashlib.sha256(
            (self.legacy_digest + sha256(WORKER) + sha256(Path(__file__))).encode()
        ).hexdigest()

    def __enter__(self):
        self.render_pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=1))
        self.score_pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=1))
        return self

    def __exit__(self, error_type, error, trace):
        try:
            if error is None:
                started = time.monotonic()
                while self.pending:
                    self.finish_score()
                self.score_wait_seconds += time.monotonic() - started
        finally:
            try:
                self.worker.close()
            finally:
                self.stack.close()

    def prefetch_views(self, object_ids, render):
        objects = iter(object_ids)
        object_id = next(objects, None)
        if object_id is None:
            return
        future = self.render_pool.submit(render, object_id)
        for next_id in objects:
            next_view = self.render_pool.submit(render, next_id)
            yield object_id, future.result
            object_id, future = next_id, next_view
        yield object_id, future.result

    def start_object(self, directory, global_train):
        self.worker.close()
        self.directory = directory
        self.global_train = global_train
        self.test_hash = None
        self.references = None

    def provenance(self, record, checkpoint):
        indices = record["train_lattice_indices"]
        frames = [self.global_train["frames"][index] for index in indices]
        cameras = {"camera_angle_x": self.global_train["camera_angle_x"], "frames": frames}
        if self.test_hash is None:
            self.test_hash = evaluation_fingerprint(self.directory)
        return {
            "iteration": record["iterations"],
            "checkpoint_sha256": sha256(checkpoint),
            "test_data_sha256": self.test_hash,
            "training_cameras_sha256": hashlib.sha256(json.dumps(cameras, sort_keys=True).encode()).hexdigest(),
            "evaluator_sha256": self.digest,
        }

    def poll_scores(self):
        while self.pending and self.pending[0][0].done():
            self.finish_score()

    def submit_score(self, path, result, name, retry):
        self.poll_scores()
        record = result["reconstructions"][name]
        checkpoint = Path(record["checkpoint_path"])
        provenance = self.provenance(record, checkpoint)
        metrics = result.setdefault("metrics", {})
        existing = result.get("metrics_provenance", {}).get(name)
        compatible = (self.digest, self.legacy_digest, LEGACY_EVALUATOR_SHA256)
        if (
            not self.args.redo
            and has_metrics_for_iteration(result, metrics, name, record["iterations"])
            and existing in ({**provenance, "evaluator_sha256": digest} for digest in compatible)
        ):
            record.update(evaluation_status="complete")
            record.pop("evaluation_error", None)
            self.save_json(path, result)
            return

        if len(self.pending) == SCORE_QUEUE_SIZE:
            started = time.monotonic()
            self.finish_score()
            waited = time.monotonic() - started
            self.score_wait_seconds += waited
            print(f"Score queue wait: {waited:.3f}s", flush=True)
        record.update(evaluation_status="running")
        record.pop("evaluation_error", None)
        self.save_json(path, result)
        try:
            predictions, references = retry(
                lambda: self.worker.request(
                    "render", Path(record["reconstruction_path"]), self.directory, checkpoint, self.test_hash
                ),
                self.args.retries,
                f"{name} held-out rendering",
            )
        except (OSError, RuntimeError) as error:
            self.fail_score(path, result, name, error)
            return
        if references is not None:
            self.references = references
        reference_images = self.references
        future = self.score_pool.submit(
            retry, lambda: self.scorer.score(predictions, reference_images),
            self.args.retries, f"{name} metric scoring",
        )
        self.pending.append((future, path, result, name, provenance))

    def finish_score(self):
        future, path, result, name, provenance = self.pending.popleft()
        try:
            scores = future.result()
        except Exception as error:
            self.fail_score(path, result, name, error)
            return
        record = result["reconstructions"][name]
        record.update(evaluation_status="complete")
        result["metrics"][name] = scores
        result.setdefault("metrics_provenance", {})[name] = provenance
        iterations = result.setdefault("metrics_iterations", {})
        iterations[name] = provenance["iteration"]
        self.copy_redundancy(result)
        self.save_json(path, result)

    @staticmethod
    def copy_redundancy(result):
        if "metrics" not in result:
            return
        copy_redundancy_metrics(result, result["metrics"], result["reconstructions"])
        iterations = set(result.get("metrics_iterations", {}).values())
        if len(iterations) == 1:
            result["metrics_iteration"] = next(iter(iterations))
        else:
            result.pop("metrics_iteration", None)

    def fail_score(self, path, result, name, error):
        result["reconstructions"][name].update(evaluation_status="failed", evaluation_error=str(error))
        self.save_json(path, result)
        object_id, experiment_id = result["object_id"], result["experiment_id"]
        print(f"Scoring failed for {object_id} / {experiment_id} / {name}: {error}", file=sys.stderr)
        if self.args.skip_failed_object:
            self.failed_objects.add(object_id)
            self.skips.record(object_id, experiment_id, error)
        elif not self.args.continue_on_error:
            raise ScoreFailure(f"Scoring failed for {object_id} / {experiment_id} / {name}") from error
