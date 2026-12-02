from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
import os
import shutil
import sys
from pathlib import Path
from uuid import UUID

# Add project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)
    print(f"Added project root to Python path: {project_root}")

from core.local_access import internal_only
from core.engine import _cached_job, _saved_answer
from core.video_entries import install_entry_archive, remember_video_reuse
from db_schemas.service_db_logic import (
    add_service_entry,
    get_or_create_service_client,
    init_service_collection,
)
import globals

app = FastAPI()

# Only Generation sends anything here: no browser access, and it must know the secret.
internal_only(app)

@app.post("/upload-service-entry/")
async def upload_service_entry(
    file: UploadFile = File(...),
    uuid: str = Form(...),
    persona: str = Form(...)
):
    target_dir = None
    try:
        # Unpacked aside and moved into place whole, so the chat page never finds a
        # half-written video while it waits for this answer.
        entries_dir = os.path.join(project_root, "data", persona, "service_db", "entries")
        try:
            target_dir, job_data = install_entry_archive(
                await file.read(), entries_dir, uuid, persona
            )
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        embeddings = {
            "answer_embedding": job_data["response"]["answer_embedding"],
            "question_embedding": job_data["query"]["query_embedding"],
        }

        # Add entry to service database
        collection = str(
            job_data.get("service_collection", job_data.get("collection", "1"))
        )
        client = get_or_create_service_client(persona)
        try:
            init_service_collection(client, collection)
            folder_path = os.path.join("data", persona, "service_db", "entries")
            add_service_entry(client, collection, embeddings, folder_path, uuid,
                              answer_version=job_data.get("configuration", {}).get("answer_version"))
        finally:
            client.close()

        return {
            "status": "success",
            "message": f"Service entry added successfully for UUID: {uuid}",
            "extracted_path": str(target_dir)
        }
    except HTTPException:
        raise
    except Exception as exc:
        if target_dir and os.path.isdir(target_dir):
            shutil.rmtree(target_dir)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/exists-similar-entry/")
async def exists_similar_entry(payload: dict = Body(...)):
    """Check the service cache before the generation worker starts a job."""
    persona = payload.get("persona")
    query = payload.get("query")
    collection = str(payload.get("collection_service", "1"))
    vector_name = payload.get("vector_name", "answer_embedding")
    version = payload.get("answer_version")
    if not persona or not query:
        return {"similar": False, "error": "persona and query are required"}
    if not isinstance(version, str) or not version:
        return {"similar": False, "score": None}

    reuse_for = payload.get("reuse_for")
    if reuse_for is not None:
        try:
            UUID(reuse_for)
        except (ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid job UUID") from exc
        result, job = _cached_job(persona, collection, query, "answer_embedding", version, require_video=True)
        # The visitor already has this text. A similar answer could say something different.
        if not result or job.get("response", {}).get("answer") != query or job.get("persona") != persona:
            return {"similar": False, "video_reused": False}
        reused = remember_video_reuse(Path(project_root) / "data", persona, reuse_for, job["uuid"])
        return {"similar": reused, "video_reused": reused, "score": result["score"]}

    client = get_or_create_service_client(persona)
    try:
        init_service_collection(client, collection)
        result = _saved_answer(client, collection, query, vector_name,
                               answer_version=version, require_video=True)
    finally:
        client.close()
    return {"similar": result is not None, "score": result["score"] if result else None}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=globals.API_GENERATION_HOST, port=globals.API_GENERATION_PORT)
