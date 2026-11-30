"""Worker log transport with in-memory streams; no pipeline or GPU imports."""

import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from hibiki.logs import LogStore

SPEC = importlib.util.spec_from_file_location(
    "worker_logs", Path(__file__).resolve().parents[1] / "generation/job_engine/worker_logs.py")
worker_logs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker_logs)


class WorkerLogTests(unittest.TestCase):
    def test_stream_and_failure_keep_the_assigned_gpu_not_cuda_zero(self):
        process = Mock(stdout=io.StringIO("hello\ntraceback\n"))
        process.wait.return_value = 7
        with patch.object(worker_logs.sys, "stdout", io.StringIO()) as output:
            worker_logs.relay(process, 5, "job-a")
            records = output.getvalue().splitlines()
        store = LogStore(["generation-engine"])
        for line in records:
            store.append("generation-engine", line)
        gpu, title, total, lines = store.snapshot(True)[0]
        self.assertEqual((gpu, title, total), ("5", "GPU 5", 4))
        self.assertIn("exited (code 7)", lines[-1])
        self.assertTrue(process.stdout.closed)

    def test_large_unicode_records_fit_the_runner_reader_limit(self):
        process = Mock(stdout=io.StringIO("😀" * 8192 + "\n"))
        process.wait.return_value = 0
        with patch.object(worker_logs.sys, "stdout", io.StringIO()) as output:
            worker_logs.relay(process, 0, "job-a")
            records = output.getvalue().splitlines()
        self.assertTrue(all(len(record) + 1 < 131072 for record in records))
        decoded = [json.loads(record[len(worker_logs.PREFIX):]) for record in records]
        self.assertEqual(decoded[1]["text"], "😀" * 8192)


if __name__ == "__main__":
    unittest.main()
