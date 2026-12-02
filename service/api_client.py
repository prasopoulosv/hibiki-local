from fastapi import FastAPI, HTTPException, Body
from pydantic import BaseModel
from fastapi.responses import StreamingResponse, FileResponse
from cryptography.fernet import Fernet, InvalidToken
import core.engine as CORE_ENGINE
from core import own_words
from core.local_access import for_the_chat_page
from core.prompt_store import PromptSetupError
from core.rag import OpenRouterAnswerError
from core.video_entries import finished_video
from core.video_progress import generation_progress
from core.persona_generator import generate_persona_prompt
from models.schemas import GeneratePromptRequest, GeneratePromptResponse
import globals
import base64
from pathlib import Path
import os
import sys
import traceback
import time
import uvicorn
from urllib.parse import quote

app = FastAPI()

DATA_ROOT = (Path(__file__).resolve().parent / "data").resolve()
VIDEO_PATH_CIPHER = Fernet(
    os.environ.get("HIBIKI_VIDEO_PATH_KEY", "").encode() or Fernet.generate_key()
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Only the chat page may call this from a browser, and only by this computer's name.
for_the_chat_page(app, globals.CHAT_PAGE_ORIGINS)

"""
Models required for the API
"""
class MessagePayload(BaseModel):
    persona: str
    collection_docs: str
    collection_gallery: str
    collection_service: str
    question: str
    # Internal eval/admin control. Normal clients should omit this and use active.
    prompt_variant: str = "active"
    force_fresh: bool = False


"""
Utils for the image encoding
"""

async def get_image(image_path: str):
    image_bytes = Path(image_path).read_bytes()
    base64_image = base64.b64encode(image_bytes).decode('utf-8')
    
    return f"data:image/jpeg;base64,{base64_image}"


def encrypt_video_path(video_path: str) -> str:
    resolved_path = str(Path(video_path).resolve())
    return VIDEO_PATH_CIPHER.encrypt(resolved_path.encode()).decode()


def resolve_video_path(encrypted_path: str) -> Path:
    try:
        decrypted_path = VIDEO_PATH_CIPHER.decrypt(encrypted_path.encode()).decode()
    except (InvalidToken, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=404, detail="Video not found") from exc

    try:
        video_path = Path(decrypted_path).resolve(strict=True)
        relative_path = video_path.relative_to(DATA_ROOT)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Video not found") from exc

    if len(relative_path.parts) < 3 or relative_path.parts[1] not in {
        "placeholders",
        "service_db",
    }:
        raise HTTPException(status_code=404, detail="Video not found")

    allowed_root = (DATA_ROOT / relative_path.parts[0] / relative_path.parts[1]).resolve()
    if video_path.suffix.lower() != ".mp4" or not video_path.is_relative_to(allowed_root):
        raise HTTPException(status_code=404, detail="Video not found")

    return video_path

# Routing for the API
@app.get("/")
async def root():
   """
   This is the health check endpoint.
   """
   return {"message": "Hello World"}


@app.get("/config.json")
def client_config():
    from hibiki import config
    return config.client_settings()


@app.get("/api/persona_asset/")
def persona_asset(kind: str):
    allowed = {"portrait": "portrait.jpg", "listening": "listening_video.mp4"}
    if kind not in allowed:
        raise HTTPException(status_code=404, detail="Asset not found")
    path = DATA_ROOT / globals.PERSONA_NAME / "assets" / allowed[kind]
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(path)

# Streaming videos
@app.get("/api/stream_video/")
async def stream_video(path: str):
    """Stream an authorized MP4 to the client in 1 MB chunks."""
    video_path = resolve_video_path(path)

    def iterfile():
        with video_path.open(mode="rb") as file:
            while chunk := file.read(1024 * 1024):
                yield chunk

    return StreamingResponse(iterfile(), media_type="video/mp4")


@app.get("/api/video_status/")
def video_status(persona: str, job_uuid: str):
    """Tell the chat page whether the video for an answer it got without one is ready,
    and how far along it is if not. A plain def: FastAPI runs it on a worker thread, so
    the call to Generation doesn't hold up other requests."""
    persona = persona.strip().lower().replace(" ", "_")
    try:
        video_path = finished_video(DATA_ROOT, persona, job_uuid)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if video_path is None:
        progress = generation_progress(globals.GENERATION_PIPELINE_URL, job_uuid)
        # Generation drops a finished job right after sending its video, so "gone" may
        # mean the video landed since the first look.
        video_path = finished_video(DATA_ROOT, persona, job_uuid) if progress.get("gone") else None
        if video_path is None:
            return {"ready": False, **progress}
    return {
        "ready": True,
        "video_url": f"/api/stream_video/?path={quote(encrypt_video_path(str(video_path)), safe='')}",
    }


@app.post("/api/chat/")
async def create_message(payload: MessagePayload = Body(...)):
    request_started = time.monotonic()
    try:
        if payload.persona != globals.PERSONA_NAME:
            raise PromptSetupError("This persona is not active. Select it on the Hibiki page first.", status_code=409)
        # Validate that required fields exist
        if not payload.question:
            raise ValueError("Question field is empty")
        # Run the full pipeline
        persona = payload.persona.strip().lower().replace(" ", "_")
        job_data, service_score, service_folder_path, service_match_found, gallery_matches, gallery_match_found, gallery_folder_path = CORE_ENGINE.run_full_pipeline(
            persona=persona,
            collection_docs=payload.collection_docs,
            collection_gallery=payload.collection_gallery,
            collection_service=payload.collection_service,
            question=payload.question,
            prompt_variant=payload.prompt_variant,
            force_fresh=payload.force_fresh,
        )

        # Get the images for the gallery
        answer = job_data["response"]["answer"]
        for i in gallery_matches:
            path = os.path.join(gallery_folder_path, i['filename'])
            if os.path.exists(path):
                i['image'] = await get_image(path)
            else:
                i['image'] = None
        
        return {
            "message": answer,
            "matches": gallery_matches,
            "sources": job_data["response"].get("sources", []),
            # Where the answer repeats the persona's own words (core/own_words.py).
            "own_words": own_words.for_answer(persona, payload.collection_docs, job_data),
            "service_match_found": service_match_found,
            "gallery_match_found": gallery_match_found,
            "service_score": service_score,
            "job_uuid": job_data["uuid"],
            "generation_pending": job_data.get("generation_pending", False),
            # Hosted runs: why a new answer isn't being recorded ("busy" or "declined").
            "video_skipped": job_data.get("video_skipped"),
            "video_url": (
                "/api/stream_video/?path="
                f"{quote(encrypt_video_path(os.path.join(service_folder_path, 'final_video.mp4')), safe='')}"
            ) if os.path.isfile(os.path.join(service_folder_path, 'final_video.mp4')) else None,
            "status": "success",
        }
    except (PromptSetupError, OpenRouterAnswerError) as e:
        raise HTTPException(status_code=e.status_code, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")
    finally:
        print(
            f"[TIMING] chat_total_seconds="
            f"{time.monotonic() - request_started:.3f}s"
        )

@app.post("/api/generate-persona-prompt", response_model=GeneratePromptResponse)
async def generate_prompt(payload: GeneratePromptRequest = Body(...)):
    try:
        persona = payload.persona.strip().lower().replace(" ", "_")
        return generate_persona_prompt(persona, payload.collection)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host=globals.API_CLIENT_HOST, port=globals.API_CLIENT_PORT)
