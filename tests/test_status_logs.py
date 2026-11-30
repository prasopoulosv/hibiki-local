"""State-only observer tests; never import the engine, database or GPU modules."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

SPEC = importlib.util.spec_from_file_location(
    "status_logs", Path(__file__).resolve().parents[1] / "generation/job_engine/status_logs.py")
status_logs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(status_logs)


class StatusLogTests(unittest.TestCase):
    def setUp(self):
        self.messages = []
        self.log = status_logs.StatusLog(self.messages.append)

    def job(self, status="waiting", gpu=None, completed=False):
        return SimpleNamespace(uuid="fake-job", status=SimpleNamespace(value=status),
                               gpu_id=gpu, completed_flag=completed)

    def test_identical_snapshots_do_not_repeat(self):
        for _ in range(20):
            self.log.jobs([self.job()])
            self.log.usage([0, 0], 2)
        self.assertEqual(len(self.messages), 2)

    def test_empty_queue_is_reported_once(self):
        for _ in range(20):
            self.log.jobs([])
        self.assertEqual(self.messages, ["[STATUS] Waiting for generation jobs."])

    def test_transitions_and_removal_are_reported(self):
        self.log.jobs([self.job()])
        self.log.jobs([self.job("running", 2)])
        self.log.jobs([self.job("failed", 2)])
        self.log.jobs([self.job("done", 2, True)])
        self.log.jobs([])
        self.assertEqual(self.messages, [
            "[JOB] fake-job: waiting", "[JOB] fake-job: running on GPU 2",
            "[JOB] fake-job: failed on GPU 2", "[JOB] fake-job: completed on GPU 2",
            "[JOB] fake-job: removed from queue"])

    def test_mutated_usage_and_return_to_idle_are_reported(self):
        usage = [0, 0]
        self.log.usage(usage, 2)
        usage[1] = 1
        self.log.usage(usage, 2)
        usage[1] = 0
        self.log.usage(usage, 2)
        self.log.usage(usage, 2)
        self.assertEqual(len(self.messages), 3)


if __name__ == "__main__":
    unittest.main()
