"""Import, isolation, resume, and runtime selection without model downloads."""
import base64
import io
import json
import os
import tempfile
import threading
from types import SimpleNamespace
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from hibiki import app, config, install, persona_app, persona_build, personas, steps, voice


def zip_data(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            entry = zipfile.ZipInfo()
            # Keep malformed names byte-for-byte, even on Windows.
            entry.filename = name
            archive.writestr(entry, content)
    return base64.b64encode(buffer.getvalue()).decode()


class PersonaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patcher = patch.object(config, "ROOT", self.root)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def intake(self, name="Ana Lopez", text=None):
        text = text or "Q: Where did you grow up?\nANA: I grew up near the river and worked on our family's farm.\nX: I visited much later."
        return personas.preview({"name": name, "archive": zip_data({"oral/interview.txt": text})})

    def create(self, intake=None):
        intake = intake or self.intake()
        return personas.create({"token": intake["token"], "roles": {"ANA": "persona"}})

    def test_import_creates_all_metadata_and_preserves_unknown_speakers(self):
        identifier = self.create()
        meta = personas.read_json(personas.data_dir(identifier) / "persona_meta.json")
        self.assertEqual(meta["name"], "Ana Lopez")
        self.assertEqual(meta["speakers"]["persona"], ["ANA"])
        self.assertEqual(meta["speakers"]["unknown"], ["X"])
        self.assertTrue(meta["hard_constraints"])
        self.assertTrue((self.root / meta["transcripts"] / "sources.json").is_file())
        self.assertEqual(personas.active()[0], "fred_hirasuna")

    def test_greek_name_and_labels_need_no_manual_id(self):
        intake = self.intake("Μαρία Παπά", "ΕΡΩΤΗΣΗ: Πού γεννήθηκες;\nΜΑΡΙΑ: Γεννήθηκα στην Αθήνα και εργάστηκα στο σχολείο της πόλης.")
        self.assertEqual(intake["language"], "el")
        identifier = personas.create({"token": intake["token"], "roles": {"ΜΑΡΙΑ": "persona", "ΕΡΩΤΗΣΗ": "interviewer"}})
        meta = personas.read_json(personas.data_dir(identifier) / "persona_meta.json")
        self.assertRegex(identifier, r"^[a-z0-9_]+$")
        self.assertIn("multilingual", meta["embedding_model"])
        self.assertEqual(meta["style_questions"]["source"], "skip")

    def test_greek_rejects_indextts_in_import_and_saved_settings(self):
        intake = self.intake("Μαρία", "ΜΑΡΙΑ: Γεννήθηκα στην Αθήνα και εργάστηκα στο σχολείο.")
        with self.assertRaisesRegex(ValueError, "does not support"):
            personas.create({"token": intake["token"], "tts": "indextts2"})
        identifier = personas.create({"token": intake["token"], "tts": "omnivoice", "roles": {"ΜΑΡΙΑ": "persona"}})
        with self.assertRaisesRegex(ValueError, "does not support"):
            voice.save(identifier, "indextts2")
        self.assertEqual(voice.requested(identifier), "omnivoice")

    def test_voice_download_plan_waits_for_built_selected_persona_and_uses_only_its_model(self):
        identifier = self.create()
        voice.save(identifier, "omnivoice")
        personas.write_json(self.root / ".hibiki/active_persona.json", {"id": identifier})
        # Importing a choice, or having a GPU, must not install a TTS model yet.
        self.assertEqual(voice.selected(), "none")
        self.assertFalse(any("omnivoice" in s.key or "indextts" in s.key for s in install.plan_steps(gpu=True)))
        personas.write_json(personas.data_dir(identifier) / "build/manifest.json", {"ready": True})
        # The voice is heard only in talking video, so text mode never downloads it.
        self.assertFalse(any(s.key.startswith("models-") for s in install.plan_steps(gpu=False)))
        keys = [s.key for s in install.plan_steps(gpu=True)]
        self.assertIn("models-omnivoice-weights", keys)
        self.assertFalse(any("indextts" in key for key in keys))
        voice.save(identifier, "none")
        self.assertFalse(any("omnivoice" in s.key or "indextts" in s.key for s in install.plan_steps(gpu=True)))

    def test_greek_synthesis_dispatches_to_omnivoice_with_language_and_never_falls_back(self):
        import importlib.util
        script = Path(__file__).resolve().parents[1] / "generation/pipeline/text_to_audio.py"
        spec = importlib.util.spec_from_file_location("hibiki_test_tts", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        intake = self.intake("Μαρία", "ΜΑΡΙΑ: Γεννήθηκα στην Αθήνα και εργάστηκα στο σχολείο.")
        identifier = personas.create({"token": intake["token"], "tts": "omnivoice", "roles": {"ΜΑΡΙΑ": "persona"}})
        personas.write_json(personas.data_dir(identifier) / "build/manifest.json", {"ready": True})
        personas.select(identifier)
        python = voice.interpreter("omnivoice")
        python.parent.mkdir(parents=True)
        python.write_bytes(b"")
        job = self.root / "job"
        personas.write_json(job / "job_data.json", {"persona": identifier, "response": {"answer": "Γεννήθηκα στην Αθήνα."}})
        def synthesize(command, **options):
            self.assertEqual(command[0], str(python))
            self.assertIn("omnivoice_inference.py", command[1])
            self.assertEqual(command[command.index("--language") + 1], "el")
            self.assertEqual(options["env"]["HIBIKI_LANGUAGE"], "el")
            (job / "generated_audio.wav").touch()
        # Generation only knows what the launcher hands it, as it would in its own process.
        from hibiki import procs
        with patch.dict(os.environ, procs.child_environment()), \
             patch.object(module.subprocess, "run", side_effect=synthesize) as run:
            self.assertTrue(module.generate_audio(job, self.root, 0).endswith("generated_audio.wav"))
            self.assertEqual(run.call_count, 1)
        voice.save(identifier, "none")
        with patch.dict(os.environ, procs.child_environment()), patch.object(module.subprocess, "run") as run, \
             self.assertRaisesRegex(ValueError, "text only"):
            module.generate_audio(job, self.root, 0)
        run.assert_not_called()

    TRANSCRIPT = "Q: Where did you grow up?\nANA: I grew up near the river and worked on the family farm."
    APPLE_DOUBLE = b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        \xff\xfe\x80"

    def originals(self, preview):
        return [source["original"] for source in preview["sources"]]

    def test_a_zip_made_by_the_mac_finder_imports(self):
        archive = zip_data({"Transcripts/interview.txt": self.TRANSCRIPT,
                            "__MACOSX/Transcripts/._interview.txt": self.APPLE_DOUBLE,
                            "Transcripts/.DS_Store": b"\x00\x00\x00\x01Bud1"})
        preview = personas.preview({"name": "Ana Lopez", "archive": archive})
        self.assertEqual(self.originals(preview), ["Transcripts/interview.txt"])

    def test_mac_resource_files_in_a_folder_are_skipped(self):
        folder = self.root / "usb drive"
        folder.mkdir()
        (folder / "interview.txt").write_text(self.TRANSCRIPT, encoding="utf-8")
        (folder / "._interview.txt").write_bytes(self.APPLE_DOUBLE)
        preview = personas.preview({"name": "Ana Lopez", "folder": str(folder)})
        self.assertEqual(self.originals(preview), ["interview.txt"])

    def test_a_copied_path_with_quotes_works(self):
        # Windows "Copy as path" adds double quotes; some tools add single ones.
        folder = self.root / "My Transcripts"
        folder.mkdir()
        (folder / "interview.txt").write_text(self.TRANSCRIPT, encoding="utf-8")
        for quoted in (f'"{folder}"', f"'{folder}'", f'  "{folder}"  '):
            with self.subTest(quoted=quoted):
                preview = personas.preview({"name": "Ana Lopez", "folder": quoted})
                self.assertEqual(self.originals(preview), ["interview.txt"])

    def test_duplicate_names_are_isolated_and_repeated_submit_is_idempotent(self):
        intake = self.intake()
        first = self.create(intake)
        self.assertEqual(self.create(intake), first)
        second = self.create()
        self.assertNotEqual(first, second)
        self.assertTrue(personas.data_dir(first).is_dir())

    def test_plain_text_requires_single_speaker_confirmation(self):
        intake = self.intake(text="I lived on a small farm by the river, where we grew fruit.")
        with self.assertRaisesRegex(ValueError, "Confirm"):
            self.create(intake)
        identifier = personas.create({"token": intake["token"], "single_speaker": True})
        self.assertEqual(personas.read_json(personas.data_dir(identifier) / "persona_meta.json")["speakers"], {})

    def test_unknown_speakers_cannot_be_automatically_selected_as_the_persona(self):
        intake = self.intake(name="Someone else")
        with self.assertRaisesRegex(ValueError, "Choose at least"):
            personas.create({"token": intake["token"]})

    def test_nested_citations_are_preserved_and_files_are_copied(self):
        archive = zip_data({"interviews/one.txt": "ANA: I grew up in a small town by the river.",
                            "interviews/sources.json": json.dumps([{"file": "one.txt", "source": "Archive citation", "format": "speech"}])})
        intake = personas.preview({"name": "Ana", "archive": archive})
        self.assertEqual(intake["sources"][0]["source"], "Archive citation")
        identifier = self.create(intake)
        stored = personas.read_json(personas.data_dir(identifier) / "transcripts" / "sources.json")
        self.assertEqual(stored[0]["format"], "speech")

    def test_archive_paths_and_expanded_size_are_bounded(self):
        for filename in ("../outside.txt", "/absolute.txt", "C:/drive.txt", "x\\escape.txt"):
            with self.subTest(filename=filename), self.assertRaisesRegex(ValueError, "Unsafe"):
                personas.preview({"name": "Ana", "archive": zip_data({filename: "data"})})
        with patch.object(personas, "MAX_BYTES", 4), self.assertRaisesRegex(ValueError, "exceed"):
            self.intake()

    def test_failed_persona_cannot_be_activated(self):
        identifier = self.create()
        with self.assertRaises(ValueError):
            personas.select(identifier)
        self.assertEqual(personas.active()[0], "fred_hirasuna")

    def test_completed_persona_config_propagates_without_changing_fred(self):
        identifier = self.create()
        folder = personas.data_dir(identifier)
        personas.write_json(folder / "build" / "manifest.json", {"ready": True})
        personas.select(identifier)
        self.assertEqual(config.persona_meta_path(), folder / "persona_meta.json")
        self.assertEqual(config.client_settings()["PERSONA_DISPLAY_NAME"], "Ana Lopez")
        self.assertEqual(config.client_settings()["LISTENING_VIDEO"], "")
        self.assertEqual(personas.child_settings(identifier)["HIBIKI_PERSONA"], identifier)
        self.assertEqual(config.PERSONA, "fred_hirasuna")

    def test_the_chat_page_gets_the_persona_description_and_sources(self):
        # Shown beside the video before the first answer, instead of empty space.
        identifier = self.create()
        personas.write_json(personas.data_dir(identifier) / "build" / "manifest.json", {"ready": True})
        meta_path = personas.data_dir(identifier) / "persona_meta.json"
        personas.write_json(meta_path, {**personas.read_json(meta_path), "description": "Farmer and teacher."})
        personas.select(identifier)
        settings = config.client_settings()
        self.assertEqual(settings["ABOUT"], "Farmer and teacher.")
        self.assertEqual(settings["SOURCES"], ["oral/interview.txt"])

    def fake_worker(self, persona, stage, out):
        folder = personas.data_dir(persona)
        for name in {"chunks": ["build/chunks.json"],
                     "databases": ["docs_db/meta.json", "service_db/meta.json", "gallery_db/meta.json", "placeholders/images.json"],
                     "prompt": ["persona_prompt.txt"], "evaluation": ["evaluation/questions.draft.json"], "validate": []}[stage]:
            personas.write_json(folder / name, {})

    def test_completed_build_continues_to_chat_without_a_separate_select(self):
        identifier = self.create()
        activated = threading.Event()
        selections = []

        def activate(persona, **options):
            selections.append((persona, options))
            activated.set()

        state = SimpleNamespace(phase=lambda: "persona", started=False, activate_persona=activate)
        controller = persona_app.Personas(state)
        build = persona_build.build
        with patch.object(persona_build, "build", side_effect=lambda persona, out: build(persona, out, worker=self.fake_worker)):
            self.assertTrue(controller.action("build", {"persona": identifier, "paid": True})["ok"])
            self.assertTrue(activated.wait(5))
        self.assertEqual(selections, [(identifier, {"video": False})])

    def test_resume_skips_completed_steps_and_changed_inputs_invalidate_them(self):
        identifier = self.create()
        calls = []

        def failing(persona, stage, out):
            calls.append(stage)
            if stage == "prompt":
                raise ValueError("temporary model failure")
            self.fake_worker(persona, stage, out)

        with self.assertRaises(ValueError):
            persona_build.build(identifier, steps.Listener(), worker=failing)
        calls.clear()

        def completing(persona, stage, out):
            calls.append(stage)
            self.fake_worker(persona, stage, out)

        persona_build.build(identifier, steps.Listener(), worker=completing)
        self.assertEqual(calls, ["prompt", "validate", "evaluation"])
        calls.clear()
        persona_build.build(identifier, steps.Listener(), worker=completing)
        self.assertEqual(calls, [])
        transcript = next((personas.data_dir(identifier) / "transcripts").glob("*.txt"))
        transcript.write_text(transcript.read_text() + "\nANA: Another memory.", encoding="utf-8")
        persona_build.build(identifier, steps.Listener(), worker=completing)
        self.assertEqual(calls, [stage for stage, _ in persona_build.BUILD_STEPS])

    def test_missing_artifact_is_rebuilt_and_build_lock_rejects_competitors(self):
        identifier = self.create()
        folder = personas.data_dir(identifier)
        persona_build.build(identifier, steps.Listener(), worker=self.fake_worker)
        (folder / "persona_prompt.txt").unlink()
        calls = []
        def worker(persona, stage, out):
            calls.append(stage)
            self.fake_worker(persona, stage, out)
        persona_build.build(identifier, steps.Listener(), worker=worker)
        self.assertEqual(calls, ["prompt", "validate", "evaluation"])
        with persona_build.build_lock(folder), self.assertRaisesRegex(ValueError, "already"):
            with persona_build.build_lock(folder):
                self.fail("A second build acquired the lock")



class AssetUploadTests(unittest.TestCase):
    """Reference videos are often larger than a JSON body should carry: the page
    streams the file itself, and the server writes it to disk as it arrives."""

    MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patcher = patch.object(config, "ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.persona = "ana_lopez"
        folder = personas.data_dir(self.persona)
        personas.write_json(folder / "persona_meta.json", {"name": "Ana Lopez"})
        personas.write_json(folder / "build" / "manifest.json", {"ready": True})
        state = SimpleNamespace(gpu_capability=False, video_requested=False)
        self.server = app.serve(state, "token", port=0)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def upload(self, kind, data, token="token"):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        conn.request("POST", f"/api/personas/asset-upload?persona={self.persona}&kind={kind}", body=data,
                     headers={"Host": f"127.0.0.1:{self.server.server_port}", "X-Hibiki-Token": token,
                              "Content-Type": "application/octet-stream"})
        response = conn.getresponse()
        body = json.loads(response.read() or b"{}")
        conn.close()
        return response.status, body

    def test_a_video_larger_than_the_old_limit_is_saved(self):
        video = self.MP4 + bytes(30 * 1024 * 1024)
        self.assertEqual(self.upload("reference", video), (200, {"ok": True}))
        saved = personas.data_dir(self.persona) / "assets" / "reference_talking_video.mp4"
        self.assertEqual(saved.stat().st_size, len(video))
        samples = self.root / "generation/data/generation_db/driving_samples" / self.persona
        self.assertEqual((samples / "reference_talking_video.mp4").stat().st_size, len(video))

    def test_the_wrong_kind_of_file_is_refused_and_nothing_is_left(self):
        status, body = self.upload("reference", b"this is not a video" * 100)
        self.assertEqual(status, 400)
        self.assertIn("MP4", body["error"])
        self.assertEqual(list((personas.data_dir(self.persona) / "assets").glob("*")), [])

    def test_a_file_over_the_limit_is_refused(self):
        with patch.object(personas, "MAX_ASSET_BYTES", 1024):
            status, body = self.upload("reference", self.MP4 + bytes(4096))
        self.assertEqual(status, 413)
        self.assertIn("smaller", body["error"])

    def test_uploads_need_the_token(self):
        self.assertEqual(self.upload("reference", self.MP4, token="wrong")[0], 403)

if __name__ == "__main__":
    unittest.main()
