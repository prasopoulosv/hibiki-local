"""A video job whose process dies without finishing must not hold the GPU forever
(job_engine/job_management.py: clean_up_failed_jobs). Run from generation/:

    .venv/bin/python -m unittest test_job_failures
"""
import os
import unittest
from types import SimpleNamespace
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


class DuplicateAnswerTests(unittest.TestCase):
    def test_video_reuse_checks_the_job_version_and_respects_generate_again(self):
        queued = SimpleNamespace(uuid="queued")
        running = SimpleNamespace(uuid="running")
        job = {
            "persona": "test_persona", "collection": "1",
            "configuration": {"answer_version": "current"},
            "response": {"answer": "Answer", "answer_embedding": [1.0, 0.0]},
        }
        old = {**job, "configuration": {"answer_version": "old"}}
        with patch.object(job_management, "get_jobs_top_down", return_value=[running]), \
                patch.object(job_management, "load_job_data", side_effect=[job, old]), \
                patch.object(job_management, "check_similarity_api", return_value=(False, {})) as lookup:
            self.assertIsNone(job_management.duplicate_job_action(None, queued))
            self.assertEqual(lookup.call_args.kwargs["job_data"], job)
            self.assertEqual(lookup.call_args.kwargs["reuse_for"], queued.uuid)
        with patch.object(job_management, "get_jobs_top_down", return_value=[running]), \
                patch.object(job_management, "load_job_data", return_value=job), \
                patch.object(job_management, "check_similarity_api") as lookup:
            self.assertEqual(job_management.duplicate_job_action(None, queued), "wait")
            lookup.assert_not_called()
        with patch.object(job_management, "load_job_data", return_value={**job, "force_fresh": True}), \
                patch.object(job_management, "get_jobs_top_down") as running_jobs, \
                patch.object(job_management, "check_similarity_api") as lookup:
            self.assertIsNone(job_management.duplicate_job_action(None, queued))
            running_jobs.assert_not_called()
            lookup.assert_not_called()

    def test_only_a_linked_video_can_replace_a_queued_recording(self):
        job = {"persona": "test_persona", "collection": "1", "configuration": {"answer_version": "current"},
               "response": {"answer": "Answer"}}
        with patch.object(job_management, "get_jobs_top_down", return_value=[]), \
                patch.object(job_management, "load_job_data", return_value=job), \
                patch.object(job_management, "check_similarity_api") as lookup:
            for reply, action in (((True, {"video_reused": True}), "drop"), ((True, {}), None),
                                  ((False, {"status": "error"}), None)):
                with self.subTest(reply=reply):
                    lookup.return_value = reply
                    self.assertEqual(job_management.duplicate_job_action(None, SimpleNamespace(uuid="queued")), action)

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
