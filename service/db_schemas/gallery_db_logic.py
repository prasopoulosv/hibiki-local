from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Distance, VectorParams
import os
import json
import uuid
import numpy as np
import sys
sys.path.append((os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from utils.embedding_utils import get_embedding
from eval.analyze_results import classify_refusal
import globals
import shutil

def get_gallery_client(persona: str):
    """
    Returns a QdrantClient for the gallery database.
    Raises FileNotFoundError if the gallery_db directory does not exist.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path = os.path.join(project_root, "data", persona, "gallery_db")
    
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Gallery DB not found at: {db_path}")
    
    return QdrantClient(path=db_path)

def get_or_create_gallery_client(persona: str):
    """Creates the Qdrant client for gallery DB, creating path if needed."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path = os.path.join(project_root, "data", persona, "gallery_db")
    os.makedirs(db_path, exist_ok=True)
    return QdrantClient(path=db_path)

def init_gallery_collection(client, collection_name: str):
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=globals.EMBEDDING_DIM, distance=Distance.COSINE),
        )

def add_gallery_entry(
    client, collection_name, embedding, caption, source, entry_id, original_filename
):
    # Add the point using UUID-based ID
    payload = {
        "caption": caption,
        "source": source,
        "filename": f"{entry_id}.jpg",
        "original_filename": original_filename,
    }

    client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=entry_id,
                vector=embedding,
                payload=payload
            )
        ]
    )
    print(f"Added entry: {entry_id}")

def populate_gallery_from_json(persona: str, collection_name: str, json_path: str, image_folder: str):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    image_output_dir = os.path.join(project_root, "data", persona, "gallery_db", "multimedia")
    print(f"Creating output directory: {image_output_dir}")
    os.makedirs(image_output_dir, exist_ok=True)

    client = get_or_create_gallery_client(persona)
    init_gallery_collection(client, collection_name)

    print(f"Loading JSON from: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    seen_filenames = set()
    added_count = 0
    for entry in data:
        original_filename = (entry.get("image_source") or "").strip()
        caption = entry.get("caption")
        source = entry.get("reference")

        if not original_filename or not caption or not source:
            print("Skipping entry with missing fields")
            continue

        if original_filename in seen_filenames:
            raise ValueError(f"Duplicate filename in JSON: {original_filename}")
        seen_filenames.add(original_filename)

        original_image_path = os.path.join(image_folder, original_filename)
        print(f"Looking for image at: {original_image_path}")
        if not os.path.exists(original_image_path):
            print(f"Skipping missing image: {original_image_path}")
            continue

        entry_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{persona}:{collection_name}:{original_filename}",
            )
        )
        new_filename = f"{entry_id}.jpg"
        new_image_path = os.path.join(image_output_dir, new_filename)
        print(f"Copying image to: {new_image_path}")

        try:
            # Copy image to dataset/images directory with new UUID name
            shutil.copy2(original_image_path, new_image_path)
            print(f"Successfully copied {original_filename} to {new_filename}")
        except Exception as e:
            print(f"Error copying image: {e}")
            raise

        # Embed the caption
        embedding = get_embedding(caption)

        add_gallery_entry(
            client=client,
            collection_name=collection_name,
            embedding=embedding,
            caption=caption,
            source=source,
            entry_id=entry_id,
            original_filename=original_filename,
        )
        added_count += 1

        print(f"Added: {original_filename} → {new_filename}")

    print(f"\nFinished populating gallery with {added_count} entries.")

def question_for_photos(question: str, answer: str):
    """The visitor's question, for photo matching, unless the persona declined to answer:
    a photo of the topic next to "I do not know" would suggest the persona knows."""
    return question if classify_refusal(answer) == "answered" else None


def search_gallery(persona: str, collection_name: str, query: str, limit: int = globals.GALLERY_DB_TOP_K,
                   question: str = None, include_answer_score: bool = False):
    """
    Search the gallery for photos whose caption matches the answer (query) or, when
    given, the visitor's question. Captions describe what a photo shows, while answers
    tell what the persona lived through, so a photo of the event asked about can score
    under the threshold against the answer alone. Each photo keeps its better score.
    """
    texts = [query] + ([question] if question else [])
    client = get_gallery_client(persona)
    try:
        best = {}
        answer_scores = {}
        for index, text in enumerate(texts):
            for hit in client.search(
                collection_name=collection_name,
                query_vector=get_embedding(text),
                limit=limit,
                score_threshold=globals.GALLERY_DB_SCORE_THRESHOLD
            ):
                if index == 0:
                    answer_scores[hit.id] = hit.score
                if hit.id not in best or hit.score > best[hit.id].score:
                    best[hit.id] = hit
    finally:
        client.close()
    results = sorted(best.values(), key=lambda hit: hit.score, reverse=True)[:limit]

    return [{
        "filename": r.payload["filename"],
        "original_filename": r.payload.get("original_filename"),
        "caption": r.payload["caption"],
        "source": r.payload["source"],
        "score": r.score,
        **({"answer_score": answer_scores.get(r.id)} if include_answer_score else {}),
    } for r in results]

# Debug/test
if __name__ == "__main__":
    persona = globals.PERSONA_NAME
    answer = "Young girl near guard tower-Ayaho Inouhye as described on back"
    COLLECTION_NAME = "1"


    matches = search_gallery(persona=persona, collection_name=COLLECTION_NAME, query=answer)
    print(matches)
    for m in matches:
        print(f"\n{m['filename']} (score: {m['score']:.3f})")
        print(f"Caption: {m['caption']}")
        print(f"Source: {m['source']}")
