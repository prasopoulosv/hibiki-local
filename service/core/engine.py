import io
import json
import os
import sys
import zipfile
from pathlib import Path

import requests
import globals

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)
from db_schemas.service_db_logic import search_service_entry, get_service_client
from db_schemas.gallery_db_logic import question_for_photos, search_gallery
from qdrant_client import models

from core import video_guard
from core.cutaways import MAX_MEDIA_BYTES, MEDIA_MEMBERS, MIKIS, select_cutaways
from core.local_access import internal_headers
from core.prompt_store import PromptSetupError
from core.rag import run_query_and_build_job_data


def _absolute_folder_path(folder_path: str) -> str:
    if os.path.isabs(folder_path):
        return folder_path
    return os.path.join(project_root, folder_path)


def _submit_generation_job(job_data: dict, cutaways=None) -> None:
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(
        archive_buffer, mode="w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        if cutaways:
            details, paths = cutaways
            attached = {}
            for kind, path in paths.items():
                try:
                    with path.open("rb") as media:
                        contents = media.read(MAX_MEDIA_BYTES + 1)
                except OSError:
                    continue
                if 0 < len(contents) <= MAX_MEDIA_BYTES:
                    archive.writestr(MEDIA_MEMBERS[kind], contents)
                    attached[kind] = details[kind]
            if attached:
                job_data = {**job_data, "cutaways": attached}
        archive.writestr(
            "job_data.json",
            json.dumps(job_data, indent=4, ensure_ascii=False),
        )

    response = requests.post(
        f"{globals.GENERATION_PIPELINE_URL}/submit_job",
        files={
            "file": (
                f"{job_data['uuid']}.zip",
                archive_buffer.getvalue(),
                "application/zip",
            )
        },
        headers=internal_headers(),
        timeout=30,
    )
    response.raise_for_status()

def _saved_answer(client, collection: str, text: str, vector_name: str):
    """The closest saved answer whose folder is still there. Deleting the folder removes
    a video (the setup page does it); its entry is then dropped from the index here, or
    it would keep being the best match and hide the next one."""
    for _ in range(3):  # a few deleted ones in a row at most
        result = search_service_entry(client, collection, text, vector_name=vector_name)
        if not result or os.path.isfile(os.path.join(_absolute_folder_path(result["folder_path"]), "job_data.json")):
            return result
        print(f"[INFO] A saved answer's folder was deleted; dropping it from the index: {result['folder_path']}")
        if result.get("id") is None:
            return None
        try:
            client.delete(collection_name=collection, points_selector=models.PointIdsList(points=[result["id"]]))
        except Exception as exc:
            print(f"[WARN] Couldn't drop the deleted answer from the index: {exc}")
            return None
    return None


def send_to_video(job_data: dict, cutaways=None) -> None:
    """Send a new answer off to be recorded. A hosted run checks it first
    (core/video_guard.py); a skipped answer says why in video_skipped."""
    job_data["generation_pending"] = False
    if video_guard.hosted():
        skipped = video_guard.reason_to_skip(job_data["response"]["answer"], globals.GENERATION_PIPELINE_URL)
        if skipped:
            job_data["video_skipped"] = skipped
            return
    try:
        _submit_generation_job(job_data, cutaways)
        job_data["generation_pending"] = True
    except requests.RequestException as exc:
        print(f"[WARN] Video generation unavailable; returning the text answer: {type(exc).__name__}")


def run_full_pipeline(
    persona: str, 
    collection_docs: str, 
    collection_gallery: str, 
    collection_service: str, 
    question: str,
    prompt_variant: str = "active",
    ):
    """
    Runs the full RAG + service DB + gallery DB pipeline for a given persona and question.
    """
    placeholder_folder_path = os.path.join(project_root, "data", persona, "placeholders")
    multimedia_folder_path = os.path.join(
        project_root, "data", persona, "gallery_db", "multimedia"
    )

    # SERVICE DB - Search for a similar entry based on question embedding
    service_client = get_service_client(persona)
    result = _saved_answer(service_client, collection_service, question, "question_embedding")
    service_client.close()
    if not result:
        # RAG - Run the query and build the job data. Errors must propagate so
        # a failed model/database call cannot be mistaken for a valid answer.
        job_data = run_query_and_build_job_data(
            persona, collection_docs, question, prompt_variant=prompt_variant
        )
        # Keep generated media in the same Service DB collection queried by the
        # caller. This also permits isolated, repeatable initialization runs.
        job_data["service_collection"] = collection_service

        # SERVICE DB - Search for a similar entry based on answer embedding
        answer = job_data["response"]["answer"]
        # Get the service client
        service_client = get_service_client(persona)
        # Search for similar entries
        result = _saved_answer(service_client, collection_service, answer, "answer_embedding")
        service_client.close()

    generate_mikis_video = False
    if result:
        #print(f"Service match found: {result}")
        service_folder_path = _absolute_folder_path(result["folder_path"])
        # Serve the matched entry's own answer so the text matches its video.
        with open(os.path.join(service_folder_path, "job_data.json"), encoding="utf-8") as f:
            job_data = json.load(f)
        service_match_found = True
        service_score = result["score"]
    else:
        #print("\nNo sufficiently similar service match found.")
        job_data["generation_pending"] = False
        meta_path = os.path.join(project_root, "data", persona, "persona_meta.json")
        with open(meta_path, encoding="utf-8") as file:
            meta = json.load(file)
        legacy = persona == "fred_hirasuna"
        if os.environ.get("HIBIKI_GENERATION_ENABLED", "1") != "0" and (legacy or meta.get("video_ready")):
            if persona == MIKIS:
                generate_mikis_video = True
            else:
                send_to_video(job_data)
        service_folder_path = placeholder_folder_path
        service_match_found = False
        service_score = 0

    # GALLERY DB - Search for similar multimedia entries
    answer = job_data["response"]["answer"]
    # The visitor's own question, even when the answer is a saved one from another asker.
    photo_question = question_for_photos(question, answer)
    can_add_cutaways = generate_mikis_video and bool(photo_question)
    gallery_matches = search_gallery(
        persona, collection_gallery, answer, question=photo_question, include_answer_score=can_add_cutaways
    )
    if generate_mikis_video:
        cutaways = None
        if can_add_cutaways:
            cutaways = select_cutaways(
                Path(project_root) / "data" / persona, answer, gallery_matches,
                search_sentence=lambda sentence: search_gallery(persona, collection_gallery, sentence),
            )
            for photo in gallery_matches:
                photo.pop("answer_score", None)
        send_to_video(job_data, cutaways)

    if gallery_matches:
        #print("\nSufficiently similar gallery match found.")
        gallery_match_found = True
        gallery_folder_path = multimedia_folder_path
    else:
        #print("\nNo sufficiently similar gallery match found.")
        gallery_match_found = False
        # Set fallback folder path
        gallery_folder_path = placeholder_folder_path
        # load fallback gallery entries from a JSON file
        fallback_json_path = os.path.join(gallery_folder_path, "images.json")
        gallery_matches = []
        with open(fallback_json_path, "r", encoding="utf-8") as f:
            gallery_matches = json.load(f)

    #for m in gallery_matches:
    #    print(f"\n{m['filename']} (score: {m['score']:.3f})")
    #    print(f"Caption: {m['caption']}")
    #    print(f"Source: {m['source']}")

    return job_data, service_score, service_folder_path, service_match_found, gallery_matches, gallery_match_found, gallery_folder_path

if __name__ == "__main__":
    persona = globals.PERSONA_NAME
    collection_docs = "1"
    collection_gallery = "1"
    collection_service = "1"
    question = "hello!"
    question = "Are you human?"
    question = "What is the capital of France?"
    print("Starting pipeline...")
    job_data, service_score, service_folder_path, service_match_found, gallery_matches, gallery_match_found, gallery_folder_path = run_full_pipeline(
        persona=persona,
        collection_docs=collection_docs,
        collection_gallery=collection_gallery,
        collection_service=collection_service,
        question=question
    )

    print("\nQuery Info JSON:")
    print(json.dumps(job_data, indent=2))
    print(f"Service match found: {service_match_found}")
    print(f"Service score: {service_score}")
    print(f"Service folder path: {service_folder_path}")
    print(f"Gallery match found: {gallery_match_found}")
    print(f"Gallery matches: {gallery_matches}")    
    print(f"Gallery folder path: {gallery_folder_path}")
