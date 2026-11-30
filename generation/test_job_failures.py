"""A video job whose process dies without finishing must not hold the GPU forever
(job_engine/job_management.py: clean_up_failed_jobs). Run from generation/:

    .venv/bin/python -m unittest test_job_failures
"""
import os
import unittest
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import globals
from job_engine import job_management
from job_queue.models import Base, Job, JobStatus


class FakeProcess:
    def __init__(self, exit_code=None):
        self.exit_code = exit_code
        self.killed = False

    def poll(self):
        return self.exit_code

    def kill(self):
        self.killed = True
        self.exit_code = -9


class GPUAssignmentTests(unittest.TestCase):
    def test_hip_selects_within_the_existing_mask_and_preserves_rocr_visibility(self):
        with patch.object(globals, "GPU_BACKEND", "rocm"), \
             patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "2,0", "ROCR_VISIBLE_DEVICES": "3,4,5"}, clear=True):
            env = job_management.get_env_for_gpu(1)
        self.assertEqual(env["HIP_VISIBLE_DEVICES"], "0")
        self.assertEqual(env["ROCR_VISIBLE_DEVICES"], "3,4,5")
        self.assertEqual(env["HIBIKI_GPU_BACKEND"], "rocm")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env)

    def test_cuda_preserves_the_existing_device_order(self):
        with patch.object(globals, "GPU_BACKEND", "cuda"), \
             patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,1"}, clear=True):
            env = job_management.get_env_for_gpu(0)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")
        self.assertNotIn("HIP_VISIBLE_DEVICES", env)


class FailedJobTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://")
        Base.metadata.create_all(engine)
        self.session = sessionmaker(bind=engine)()
        self.addCleanup(self.session.close)
        for patcher in (patch.object(globals, "gpu_usage", [1]), patch.object(globals, "MAX_GPUS", 1),
                        patch.dict(job_management._processes, clear=True)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def job(self, uuid, process, started=0.0, completed=False):
        self.session.add(Job(uuid=uuid, status=JobStatus.running, completed_flag=completed, gpu_id=0))
        self.session.commit()
        job_management._processes[uuid] = (process, started)

    def remaining(self):
        return [job.uuid for job in self.session.query(Job).all()]

    def test_a_job_that_crashed_frees_the_gpu_and_is_dropped(self):
        self.job("crashed", FakeProcess(exit_code=1))
        job_management.clean_up_failed_jobs(self.session, now=60.0)
        self.assertEqual(self.remaining(), [])
        self.assertEqual(globals.gpu_usage, [0])  # the next video can start

    def test_a_job_still_working_is_left_alone(self):
        self.job("working", FakeProcess())
        job_management.clean_up_failed_jobs(self.session, now=60.0)
        self.assertEqual(self.remaining(), ["working"])
        self.assertEqual(globals.gpu_usage, [1])

    def test_a_finished_job_is_left_to_the_usual_clean_up(self):
        self.job("finished", FakeProcess(exit_code=0), completed=True)
        job_management.clean_up_failed_jobs(self.session, now=60.0)
        self.assertEqual(self.remaining(), ["finished"])
        self.assertEqual(globals.gpu_usage, [1])

    def test_a_job_that_runs_far_too_long_is_stopped_and_dropped(self):
        stuck = FakeProcess()
        self.job("stuck", stuck, started=0.0)
        job_management.clean_up_failed_jobs(self.session, now=job_management.JOB_TIME_LIMIT_SECONDS + 1)
        self.assertTrue(stuck.killed)
        self.assertEqual(self.remaining(), [])
        self.assertEqual(globals.gpu_usage, [0])


if __name__ == "__main__":
    unittest.main()
