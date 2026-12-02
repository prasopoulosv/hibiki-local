"""Voice models only matter for talking video: text mode never waits for one,
and an install that already had video keeps it when voice choices arrive."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import app_state, checks, config, dashboard, install, keys, persona_app, personas, procs, system, voice  # noqa: E402

SAMPLES = ("sample_audio.wav", "reference_talking_video.mp4", "listening_video.mp4")


class Supervisor:
    services = []

    def stop_all(self):
        pass


class VoiceVideoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for patcher in (patch.object(config, "ROOT", self.root),
                        patch.object(config, "ENV_FILE", self.root / ".env"),
                        patch.object(procs, "leftovers", return_value=[]),
                        patch.dict(os.environ, {"HIBIKI_GPU_BACKEND": "cuda"})):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop("HIBIKI_NO_GPU", None)
        for repo in config.REPOS:
            repo.path.mkdir(parents=True, exist_ok=True)

    def fred(self, *, indextts=False):
        """Fred as he ships (prompt, database, video references), optionally with
        the IndexTTS-2 install every video setup made before voice choices existed."""
        folder = personas.data_dir(config.PERSONA)
        personas.write_json(folder / "persona_meta.json", {"name": "Fred Hirasuna"})
        (folder / "docs_db").mkdir(exist_ok=True)
        (folder / "persona_prompt.txt").write_text("Fred", encoding="utf-8")
        samples = self.root / config.GENERATION / "data/generation_db/driving_samples" / config.PERSONA
        samples.mkdir(parents=True, exist_ok=True)
        for name in SAMPLES:
            (samples / name).write_bytes(b"x")
        if indextts:
            model = voice.model_root("indextts2")
            python = system.venv_python(model / ".venv")
            python.parent.mkdir(parents=True)
            python.write_bytes(b"")
            (model / "checkpoints_2").mkdir(parents=True)
            (model / "checkpoints_2" / "config.yaml").write_text("x", encoding="utf-8")

    def state(self, *, gpu):
        return app_state.AppState(gpu=gpu, guided=True, supervisor=Supervisor(),
                                  run_checks=lambda gpu: checks.Report())

    # --- An install that already had video keeps it ------------------------------

    def test_an_install_that_had_video_keeps_fred_speaking_with_indextts(self):
        self.fred(indextts=True)
        self.assertEqual(voice.requested(config.PERSONA), "indextts2")
        state = self.state(gpu=True)
        self.assertTrue(state.video_requested)
        self.assertTrue(state.gpu)

    def test_a_fresh_install_still_starts_in_text(self):
        self.fred()
        self.assertEqual(voice.requested(config.PERSONA), "none")
        state = self.state(gpu=True)
        self.assertFalse(state.video_requested)
        self.assertFalse(state.gpu)

    def test_a_saved_text_choice_wins_over_the_old_install(self):
        self.fred(indextts=True)
        personas.write_json(self.root / ".hibiki/setup.json", {"persona": config.PERSONA, "video": False})
        self.assertFalse(self.state(gpu=True).gpu)
        self.assertFalse(procs.has_generation_for_persona())

    def test_the_terminal_runner_keeps_video_for_an_old_install(self):
        self.fred(indextts=True)
        self.assertTrue(procs.has_generation_for_persona())

    def test_terminal_dashboard_can_enable_video_from_text_mode(self):
        self.choose_omnivoice()
        settings_file = self.root / ".hibiki/setup.json"
        personas.write_json(settings_file, {"persona": config.PERSONA, "video": False})
        supervisor = procs.Supervisor([service for service in config.SERVICES if not service.gpu])
        with patch.object(dashboard.app, "serve") as serve:
            dashboard.serve(supervisor, gpu=True)
        state = serve.call_args.args[0]
        controller = persona_app.Personas(state)
        settings = controller.settings()
        self.assertTrue(settings["gpu_available"])
        self.assertFalse(settings["video"])
        self.assertFalse(state.gpu)
        self.assertEqual(settings["video_blockers"]["omnivoice"], "")

        with patch.object(state, "recheck"), patch.object(state, "advance"):
            controller.action("settings", {"persona": config.PERSONA, "tts": "omnivoice", "video": True})
        self.assertTrue(state.gpu)
        self.assertTrue(any(service.gpu for service in supervisor.services))
        self.assertTrue(procs.has_generation_for_persona())

    # --- The Service sees the current voice choice -------------------------------

    def test_choosing_a_voice_model_updates_the_video_flag_the_service_reads(self):
        # Media was added while the persona was text only, so it was saved as not
        # video ready; choosing a voice model later must reach persona_meta.json.
        folder = personas.data_dir("greek_persona")
        personas.write_json(folder / "persona_meta.json", {"name": "Greek", "language": "el", "video_ready": False})
        personas.write_json(folder / "build" / "manifest.json", {"ready": True, "steps": {}})
        samples = folder / "assets"
        samples.mkdir(parents=True)
        for name in SAMPLES:
            (samples / name).write_bytes(b"x")

        voice.save("greek_persona", "omnivoice")
        self.assertIs(personas.read_json(folder / "persona_meta.json")["video_ready"], True)
        self.assertEqual(personas.child_settings("greek_persona")["HIBIKI_REFERENCE_DIR"], str(samples))

        voice.save("greek_persona", "none")
        self.assertIs(personas.read_json(folder / "persona_meta.json")["video_ready"], False)

    def test_choosing_freds_voice_model_leaves_his_shipped_files_alone(self):
        self.fred()
        meta = personas.data_dir(config.PERSONA) / "persona_meta.json"
        shipped = meta.read_bytes()
        voice.save(config.PERSONA, "indextts2")
        self.assertEqual(meta.read_bytes(), shipped)

    # --- Turning video on explains what's missing --------------------------------

    def test_video_with_text_only_says_to_choose_a_voice_model(self):
        self.fred()
        with self.assertRaisesRegex(ValueError, "voice model"):
            self.state(gpu=True).activate_persona(config.PERSONA, video=True, tts="none")

    def test_video_without_a_gpu_says_so(self):
        self.fred()
        with self.assertRaisesRegex(ValueError, "NVIDIA"):
            self.state(gpu=False).activate_persona(config.PERSONA, video=True, tts="indextts2")

    def test_radeon_video_offers_omnivoice_and_preserves_the_other_voice_environment(self):
        self.fred()
        with patch.dict(os.environ, {"HIBIKI_GPU_BACKEND": "rocm"}):
            self.assertEqual(voice.video_blocker(config.PERSONA, "omnivoice", gpu=True), "")
            self.assertIn("Choose OmniVoice", voice.video_blocker(config.PERSONA, "indextts2", gpu=True))
            self.assertEqual(voice.interpreter("omnivoice").parent.parent.name, f".venv-{system.rocm_group()}")
            self.assertEqual(voice.interpreter("indextts2").parent.parent.name, ".venv")

    def test_the_page_gets_the_reason_for_every_voice_choice(self):
        self.fred()
        controller = persona_app.Personas(SimpleNamespace(gpu_capability=True, video_requested=False))
        row = next(p for p in controller.snapshot()["personas"] if p["id"] == config.PERSONA)
        self.assertIn("voice model", row["video_blockers"]["none"])
        self.assertEqual(row["video_blockers"]["indextts2"], "")
        self.assertIn("voice model", controller.settings()["video_blockers"]["none"])
        no_gpu = persona_app.Personas(SimpleNamespace(gpu_capability=False, video_requested=False))
        row = next(p for p in no_gpu.snapshot()["personas"] if p["id"] == config.PERSONA)
        self.assertTrue(all("NVIDIA" in reason for reason in row["video_blockers"].values()))

    # --- Text mode never waits for a voice model ---------------------------------

    def choose_omnivoice(self):
        self.fred()
        voice.save(config.PERSONA, "omnivoice")

    def test_text_mode_installs_no_voice_model(self):
        self.choose_omnivoice()
        self.assertFalse([s.key for s in install.plan_steps(gpu=False) if s.key.startswith("models-")])
        video = [s.key for s in install.plan_steps(gpu=True)]
        self.assertIn("models-omnivoice-weights", video)
        self.assertFalse([key for key in video if "indextts" in key])

    def test_text_mode_does_not_check_the_voice_model(self):
        self.choose_omnivoice()
        voice_checks = [c for c in checks.build_checks(gpu=False) if "voice model" in c.name]
        self.assertTrue(voice_checks)
        statuses = {status for _, status, _ in checks.run(voice_checks, gpu=False).results}
        self.assertEqual(statuses, {checks.Status.SKIP})

    def test_text_mode_needs_no_disk_space_for_a_voice_model(self):
        self.fred()
        before = checks.space_needed_gb(False)
        voice.save(config.PERSONA, "omnivoice")
        self.assertEqual(checks.space_needed_gb(False), before)

    def text_to_audio(self):
        import importlib.util
        script = REPO / "generation/pipeline/text_to_audio.py"
        spec = importlib.util.spec_from_file_location("hibiki_test_text_to_audio", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def job(self, persona=config.PERSONA):
        job = self.root / "job"
        personas.write_json(job / "job_data.json", {"persona": persona, "response": {"answer": "Hello."}})
        return job

    def test_a_missing_voice_model_during_video_points_to_settings(self):
        module = self.text_to_audio()
        self.fred()
        voice.save(config.PERSONA, "indextts2")
        with patch.dict(os.environ, procs.child_environment()), self.assertRaises(FileNotFoundError) as raised:
            module.generate_audio(self.job(), self.root, 0)
        hints = procs.explain(f"FileNotFoundError: {raised.exception}", for_page=True)
        self.assertTrue(hints and "Settings" in hints[0], hints)

    def test_generation_runs_without_the_launcher_package(self):
        # generation/ can run on its own (say, on a separate GPU machine): it must
        # not import hibiki/, only read what the launcher puts in its environment.
        blocked = {name: None for name in ("hibiki", "hibiki.personas", "hibiki.voice", "hibiki.config")}
        with patch.dict(sys.modules, blocked), patch.dict(os.environ, {"HIBIKI_TTS_PROVIDER": "none"}):
            module = self.text_to_audio()
            with self.assertRaisesRegex(ValueError, "text only"):
                module.generate_audio(self.job(), self.root, 0)

    def test_a_job_made_for_another_persona_is_refused(self):
        # After switching persona, a job queued earlier must not speak in the new voice.
        module = self.text_to_audio()
        with patch.dict(os.environ, {"HIBIKI_PERSONA": "ana_lopez", "HIBIKI_TTS_PROVIDER": "omnivoice"}), \
             patch.object(module.subprocess, "run") as run, self.assertRaisesRegex(ValueError, "another persona|Ask again"):
            module.generate_audio(self.job(config.PERSONA), self.root, 0)
        run.assert_not_called()

    def test_a_voice_environment_from_another_computer_is_named(self):
        self.choose_omnivoice()
        (voice.model_root("omnivoice") / ".venv").mkdir(parents=True)
        check = next(c for c in checks.build_checks(gpu=True) if "voice model" in c.name)
        self.assertIn("another computer", check.test())


if __name__ == "__main__":
    unittest.main()
