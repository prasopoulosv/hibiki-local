import io
import hashlib
import json
import os
import shutil
import sys
import zipfile
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import requests
import globals

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)
from db_schemas.service_db_logic import add_service_entry, init_service_collection, search_service_entry, get_service_client
from db_schemas.gallery_db_logic import question_for_photos, search_gallery
from qdrant_client import models

from core import page_retrieval, rag, video_guard
from core.cutaways import MAX_MEDIA_BYTES, MEDIA_MEMBERS, MIKIS, select_cutaways
from core.local_access import internal_headers
from core.rag import run_query_and_build_job_data


@lru_cache(maxsize=32)
def _file_revision(path, size, mtime_ns, ctime_ns):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _retrieval_metadata(folder, collection, mode, page_data, prompt, settings):
    if not collection or collection in {".", ".."} or "/" in collection or "\\" in collection:
        raise ValueError("Invalid document collection name")
    index = folder / "docs_db" / "collection" / collection / "storage.sqlite"
    # The split index may not have been restored on this computer yet.
    if not index.is_file() and index.with_suffix(".sqlite.parts.json").is_file():
        from db_schemas.index_parts import restore_index
        restore_index(index.with_suffix(".sqlite.parts.json"))
    if not index.is_file():
        return {"retrieval_mode": mode}
    stat = index.stat()
    corpus = _file_revision(index, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if page_data:
        corpus = hashlib.sha256(f"{corpus}:{page_data[2]}".encode()).hexdigest()
    version = _answer_version(folder, collection, mode, corpus, prompt, settings)
    return {"retrieval_mode": mode, "corpus_revision": corpus, "answer_version": version}


def _answer_version(folder, collection, mode, corpus, prompt, settings):
    version_inputs = {
        "prompt": prompt,
        "persona": folder.name,
        "collection": collection,
        "corpus": corpus,
        "retrieval": mode,
        "top_k": globals.DOCS_DB_TOP_K,
        "min_score": globals.DOCS_DB_MIN_SCORE,
        "budget": globals.MAX_TOKENS,
        "embedding": globals.EMBEDDING_MODEL,
        "embedding_revision": globals.config.get("EMBEDDING_REVISION"),
        "model": {key: value for key, value in settings.items() if key != "api_key"},
    }
    return hashlib.sha256(json.dumps(version_inputs, sort_keys=True).encode()).hexdigest()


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

def _saved_answer(client, collection: str, text: str, vector_name: str, *,
                  answer_version=None, require_video=False):
    """Find the closest eligible answer and drop index entries for missing files."""
    filters = {"answer_version": answer_version, "require_video": require_video} if answer_version else {}
    for _ in range(3):  # a few deleted ones in a row at most
        result = search_service_entry(client, collection, text, vector_name=vector_name, **filters)
        if not result:
            return None
        folder = Path(_absolute_folder_path(result["folder_path"]))
        if (folder / "job_data.json").is_file() and (not require_video or (folder / "final_video.mp4").is_file()):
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


def _cached_job(persona, collection, text, vector_name, version, require_video):
    if not version:
        return None, None
    try:
        with closing(get_service_client(persona)) as client:
            result = _saved_answer(client, collection, text, vector_name,
                                   answer_version=version, require_video=require_video)
            if result:
                path = Path(_absolute_folder_path(result["folder_path"])) / "job_data.json"
                job = json.loads(path.read_text(encoding="utf-8"))
                if job.get("configuration", {}).get("answer_version") == version:
                    job["generation_pending"] = False
                    return result, job
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[WARN] Couldn't read a saved answer: {exc}")
    return None, None


def _save_text(persona, collection, job):
    version = job["configuration"].get("answer_version")
    if not version:
        return
    folder = Path("data") / persona / "service_db" / "text_entries"
    entry = Path(project_root) / folder / job["uuid"]
    created = False
    try:
        with closing(get_service_client(persona)) as client:
            init_service_collection(client, collection)
            entry.mkdir(parents=True, exist_ok=False)
            created = True
            (entry / "job_data.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
            add_service_entry(client, collection, {
                "answer_embedding": job["response"]["answer_embedding"],
                "question_embedding": job["query"]["query_embedding"],
            }, str(folder), job["uuid"], answer_version=version, has_video=False)
    except (OSError, RuntimeError, ValueError) as exc:
        if created:
            shutil.rmtree(entry, ignore_errors=True)
        print(f"[WARN] Couldn't save the text answer: {exc}")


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
        if cutaways is None:
            _submit_generation_job(job_data)
        else:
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
    *,
    force_fresh: bool = False,
    ):
    """
    Runs the full RAG + service DB + gallery DB pipeline for a given persona and question.
    """
    placeholder_folder_path = os.path.join(project_root, "data", persona, "placeholders")
    multimedia_folder_path = os.path.join(
        project_root, "data", persona, "gallery_db", "multimedia"
    )

    folder = Path(project_root) / "data" / persona
    mode = page_retrieval.mode_for(persona, os.environ.get("HIBIKI_MIKIS_PAGE_RETRIEVAL"))
    page_data = page_retrieval.page_index(folder / "transcripts") if mode == page_retrieval.PAGES else None
    settings = rag.resolve_llm()
    prompt = rag.get_persona_prompt(persona, prompt_variant)
    metadata = _retrieval_metadata(folder, collection_docs, mode, page_data, prompt, settings)

    def metadata_for_settings(used_settings):
        corpus = metadata.get("corpus_revision")
        if used_settings is settings or not corpus:
            return metadata
        return {**metadata, "answer_version": _answer_version(folder, collection_docs, mode, corpus, prompt, used_settings)}

    version = None if force_fresh else metadata.get("answer_version")
    meta = folder / "persona_meta.json"
    use_video = os.environ.get("HIBIKI_GENERATION_ENABLED", "1") != "0" and (
        persona == "fred_hirasuna" or (
            meta.is_file() and json.loads(meta.read_text(encoding="utf-8")).get("video_ready")
        )
    )
    result, job_data = _cached_job(persona, collection_service, question, "question_embedding", version, use_video)
    if not result:
        # RAG - Run the query and build the job data. Errors must propagate so
        # a failed model/database call cannot be mistaken for a valid answer.
        job_data = run_query_and_build_job_data(
            persona, collection_docs, question, prompt_variant=prompt_variant,
            llm_settings=settings, prompt_template=prompt, page_data=page_data, metadata_for_settings=metadata_for_settings,
        )
        # Keep generated media in the same Service DB collection queried by the
        # caller. This also permits isolated, repeatable initialization runs.
        job_data["service_collection"] = collection_service
        if force_fresh:
            job_data["force_fresh"] = True

        # SERVICE DB - Search for a similar entry based on answer embedding
        answer = job_data["response"]["answer"]
        version = None if force_fresh else job_data["configuration"].get("answer_version")
        result, saved_job = _cached_job(persona, collection_service, answer, "answer_embedding", version, use_video)
        if result:
            job_data = saved_job

    generate_mikis_video = False
    if result:
        #print(f"Service match found: {result}")
        service_folder_path = _absolute_folder_path(result["folder_path"])
        service_match_found = True
        service_score = result["score"]
    else:
        #print("\nNo sufficiently similar service match found.")
        job_data["generation_pending"] = False
        if use_video:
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

    if not service_match_found and not job_data["generation_pending"]:
        _save_text(persona, collection_service, job_data)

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
