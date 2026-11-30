import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from job_queue.models import Job, JobStatus
from job_queue.session import SessionLocal, init_db
from utils.config_loader import load_config


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
GENERATION_DB_DIR = PROJECT_ROOT / "data" / "generation_db"
DEBUG_REQUEST_DIR = PROJECT_ROOT / "data" / "debug_job_requests"


def require_enabled() -> None:
    config = load_config(str(CONFIG_PATH))
    enabled = config.get("debug", {}).get("enabled", False)

    if not enabled:
        print(
            "Debug job tester is disabled. "
            "Set debug.enabled: true in config/config.yaml."
        )
        sys.exit(1)

def prompt_yes_no(message: str, default: bool = False) -> bool:
    default_text = "Y/n" if default else "y/N"

    while True:
        value = input(f"{message} [{default_text}]: ").strip().lower()

        if not value:
            return default

        if value in {"y", "yes"}:
            return True

        if value in {"n", "no"}:
            return False

        print("Please answer yes or no.")
def prompt(message: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    value = input(f"{message}{suffix}: ").strip()

    if value:
        return value

    if default is not None:
        return default

    raise ValueError(f"{message} is required")


def build_interactive_payload() -> dict:
    job_uuid = str(uuid.uuid4())

    persona = prompt("Persona")
    collection = prompt("Collection", "1")
    question = prompt("Question")
    answer = prompt("Answer")

    answer_embedding_text = prompt(
        "Answer embedding as JSON array",
        "[0.0]",
    )

    try:
        answer_embedding = json.loads(answer_embedding_text)
    except json.JSONDecodeError as exc:
        raise ValueError("Answer embedding must be valid JSON") from exc
    similar_entry_exists = prompt_yes_no(
        "Should the stubbed service DB report a similar entry?",
        default=False,
    )

    send_to_service_db = prompt_yes_no(
        "Should this debug job be sent to the real service DB?",
        default=False,
    )

    preserve_artifacts = prompt_yes_no(
        "Should generated artifacts be preserved?",
        default=True,
    )
    return {
        "uuid": job_uuid,
        "debug_run": True,
        "debug_options": {
            "similarity_result": similar_entry_exists,
            "send_to_service_db": send_to_service_db,
            "preserve_artifacts": preserve_artifacts,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "persona": persona,
        "collection": collection,
        "query": {
            "question": question,
            "query_embedding": [],
        },
        "response": {
            "answer": answer,
            "answer_embedding": answer_embedding,
            "sources": [],
        },
        "configuration": {},
    }



def load_payload(payload_path: str | None) -> dict:
    if payload_path:
        with open(payload_path, "r", encoding="utf-8") as file:
            payload = json.load(file)

        # Accept either the raw job object or the HTTP-style {"data": {...}}
        if "data" in payload and isinstance(payload["data"], dict):
            payload = payload["data"]

        return payload

    return build_interactive_payload()


def submit_job(payload: dict) -> str:
    job_uuid = payload.get("uuid")

    if not job_uuid:
        raise ValueError("Payload must contain a non-empty 'uuid' field")

    if not payload.get("persona"):
        raise ValueError("Payload must contain a non-empty 'persona' field")

    job_folder = GENERATION_DB_DIR / job_uuid
    job_folder.mkdir(parents=True, exist_ok=False)

    job_json_path = job_folder / "job_data.json"
    request_json_path = DEBUG_REQUEST_DIR / f"{job_uuid}.json"
    DEBUG_REQUEST_DIR.mkdir(parents=True, exist_ok=True)

    with open(job_json_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4, ensure_ascii=False)

    # Preserve the submitted request as a separate debug artifact.
    with open(request_json_path, "w", encoding="utf-8") as file:
        json.dump({"data": payload}, file, indent=4, ensure_ascii=False)

    init_db()

    try:
        with SessionLocal() as session:
            job = Job(
                uuid=job_uuid,
                status=JobStatus.waiting,
                completed_flag=False,
            )
            session.add(job)
            session.commit()
    except Exception:
        # Avoid leaving an orphaned generation folder if DB insertion fails.
        if job_folder.exists():
            for child in job_folder.iterdir():
                child.unlink()
            job_folder.rmdir()
        raise

    return job_uuid


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactively submit a debug job to the local generation queue."
    )
    parser.add_argument(
        "--payload",
        help="Optional JSON file containing a complete job payload.",
    )
    args = parser.parse_args()

    require_enabled()

    payload = load_payload(args.payload)
    job_uuid = submit_job(payload)

    print(f"\nSubmitted debug job: {job_uuid}")
    print(f"Job JSON: data/generation_db/{job_uuid}/job_data.json")
    print("The existing job engine will process it when running.")


if __name__ == "__main__":
    main()
