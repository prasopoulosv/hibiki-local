"""Actions for the persona wizard, behind the main app's host/token checks."""
from __future__ import annotations
import threading
from . import persona_build, personas, voice


class Personas:
    def __init__(self, state):
        self.state = state
        self.builds = persona_build.Builds()
        self.state.persona_builds = self.builds
        self.lock = threading.Lock()

    def video_blockers(self, identifier: str) -> dict[str, str]:
        """For each voice model: why video can't be turned on with it ("" if it can).
        The page shows these next to the video switch, so it never offers a choice
        the backend would refuse."""
        return {model: voice.video_blocker(identifier, model, self.state.gpu_capability) for model in voice.MODELS}

    def snapshot(self):
        rows = personas.list_personas()
        return {"personas": [{**p, "tts": voice.requested(p["id"]), "video_ready": voice.video_ready(p["id"]),
                              "video_blockers": self.video_blockers(p["id"])} for p in rows],
                "active": personas.active()[0], "build": self.builds.snapshot(),
                "video": self.state.video_requested,
                "voice_models": {lang: voice.catalogue(lang) for lang in {p["language"] for p in rows}}}

    def settings(self):
        identifier, meta = personas.active()
        return {"persona": identifier, "name": meta.get("name", identifier), "language": meta.get("language", "en"),
                "tts": voice.requested(identifier), "models": voice.catalogue(meta.get("language", "en")),
                "video": self.state.video_requested, "video_ready": voice.video_ready(identifier),
                "video_blockers": self.video_blockers(identifier),
                "gpu_available": self.state.gpu_capability}

    def action(self, action: str, body: dict) -> dict:
        with self.lock:
            if action == "preview":
                return personas.preview(body)
            if action == "review":
                if self.builds.progress and self.builds.progress.running:
                    raise ValueError("Wait for the current task before changing evaluation questions")
                identifier = str(body.get("persona", ""))
                path = personas.data_dir(identifier) / "evaluation" / "questions.draft.json"
                draft = personas.read_json(path)
                if not draft:
                    raise ValueError("Build the draft evaluation first")
                updates = {item["id"]: item for item in body.get("items", [])}
                for item in draft["items"]:
                    if item["id"] in updates:
                        update = updates[item["id"]]
                        question = str(update.get("question", item["question"])).strip()
                        if not question or len(question) > 4000:
                            raise ValueError("Each question must have between 1 and 4,000 characters")
                        item["question"] = question
                        item["reviewed"] = update.get("reviewed") is True
                draft["status"] = "reviewed" if draft["items"] and all(i["reviewed"] for i in draft["items"]) else "draft_needs_review"
                personas.write_json(path, draft)
                return {"ok": True}
            if action in {"create", "build", "evaluate"}:
                if self.state.phase() in {"checking", "computer", "install", "installing", "install_failed", "key", "stopping"}:
                    raise ValueError("Finish system setup and add your key before building a persona")
                if body.get("paid") is not True:
                    raise ValueError("Confirm the billed model work before starting")
                if self.builds.progress and self.builds.progress.running:
                    raise ValueError("Wait for the current persona task to finish")
                identifier = personas.create(body) if action == "create" else str(body.get("persona", ""))
                manifest = personas.read_json(personas.data_dir(identifier) / "build" / "manifest.json", {})
                if identifier == personas.active()[0] and action != "evaluate" and not manifest.get("steps", {}).get("validate"):
                    raise ValueError("Select another persona before rebuilding this one")
                resume = identifier == personas.active()[0] and self.state.started
                if resume:
                    self.state.stop_services(wait=True)

                def continue_setup():
                    with self.lock:
                        try:
                            if action != "evaluate" and any(p["id"] == identifier and p["ready"] for p in personas.list_personas()):
                                self.state.activate_persona(identifier, video=self.state.video_requested if resume else False)
                            elif resume:
                                self.state.recheck()
                                self.state.start_services()
                        except Exception as exc:
                            with self.builds.progress.lock:
                                self.builds.progress.failed = {"title": "Starting persona", "message": str(exc), "hints": []}

                return {"ok": self.builds.start(identifier, evaluation=action == "evaluate",
                                                on_done=continue_setup), "persona": identifier}
            if action in {"select", "settings"}:
                identifier = str(body.get("persona", ""))
                if self.builds.progress and self.builds.progress.running:
                    raise ValueError("Wait for the current persona task before switching")
                if not any(p["id"] == identifier and p["ready"] for p in personas.list_personas()):
                    raise ValueError("Finish the build before opening chat")
                if self.state.install.running:
                    raise ValueError("Wait for installation to finish before changing the persona's model")
                self.state.activate_persona(identifier, video=body.get("video") is True,
                                            tts=str(body["tts"]) if "tts" in body else None)
                return {"ok": True}
            raise ValueError("Unknown persona action")

    def upload_asset(self, identifier: str, kind: str, stream, length: int) -> dict:
        with self.lock:
            if self.builds.progress and self.builds.progress.running:
                raise ValueError("Wait for the current persona task before adding media")
            personas.save_asset(identifier, kind, stream, length)
            return {"ok": True}

    def document(self, kind: str, identifier: str):
        folder = personas.data_dir(identifier) / "evaluation"
        if kind == "questions":
            path = folder / "questions.draft.json"
        else:
            latest = personas.read_json(folder / "latest.json", {})
            name = latest.get("file", "")
            if not name or not name.startswith("report_") or "/" in name or "\\" in name:
                raise ValueError("No evaluation report yet")
            path = folder / name
        if not path.is_file():
            raise ValueError("Build the persona first")
        return personas.read_json(path)
