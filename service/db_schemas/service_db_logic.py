import os
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Distance, VectorParams, Filter, FieldCondition, MatchValue
import sys
sys.path.append((os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from utils.embedding_utils import get_embedding
import globals
from datetime import datetime
from utils.uuid_utils import generate_uuid
import globals
import json
from qdrant_client.models import NamedVectorStruct

# --- Setup ---
def get_or_create_service_client(persona: str):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path = os.path.join(project_root, "data", persona,"service_db")
    os.makedirs(db_path, exist_ok=True)
    return QdrantClient(path=db_path)

def get_service_client(persona: str):
    """
    Returns a QdrantClient for the service database.
    Raises FileNotFoundError if the service_db directory does not exist.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path = os.path.join(project_root, "data", persona, "service_db")
    
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Service DB not found at: {db_path}")
    
    return QdrantClient(path=db_path)

def init_service_collection(client, collection_name: str = "1"):
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "answer_embedding": VectorParams(
                    size=globals.EMBEDDING_DIM,
                    distance=Distance.COSINE
                ),
                "question_embedding": VectorParams(
                    size=globals.EMBEDDING_DIM,
                    distance=Distance.COSINE
                )
            },
        )

# --- Add or update service entry ---
def add_service_entry(client, collection_name: str, embeddings: dict, folder_path: str, entry_id: str,
                      *, answer_version: str | None = None, has_video: bool = True):
    """
    embeddings: dict like {"answer_embedding": [...], "question_embedding": [...]}
    """
    payload = {"folder_path": os.path.join(folder_path, entry_id)}
    if answer_version:
        payload.update(answer_version=answer_version, has_video=has_video)

    client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=entry_id,
                vector=embeddings,
                payload=payload
            )
        ]
    )
    print(f"Upserted service entry with ID: {entry_id}")

# --- Search for similar entry ---
def search_service_entry(client, collection_name: str, query: str, vector_name: str = "answer_embedding", limit: int = 1,
                         *, answer_version: str | None = None, require_video: bool = False):
    """
    Search for similar entries in the service database.
    
    Args:
        client: QdrantClient instance
        collection_name: Name of the collection to search
        query: Query string to search for
        vector_name: Name of the vector to search against ("answer_embedding" or "question_embedding")
        limit: Number of results to return
        
    Returns:
        Dictionary with folder_path and score if match found, None otherwise
    """
    if vector_name == "answer_embedding":
        score_threshold = globals.SERVICE_DB_ANSWER_SIMILARITY_THRESHOLD
    elif vector_name == "question_embedding":
        score_threshold = globals.SERVICE_DB_QUESTION_SIMILARITY_THRESHOLD

    filters = []
    if answer_version:
        filters.append(FieldCondition(key="answer_version", match=MatchValue(value=answer_version)))
    if require_video:
        filters.append(FieldCondition(key="has_video", match=MatchValue(value=True)))

    try:
        query_embedding = get_embedding(query)
        
        # Use the correct search parameters for Qdrant client with named vectors
        results = client.search(
            collection_name=collection_name,
            query_vector=(vector_name, query_embedding),
            limit=limit,
            score_threshold=score_threshold,
            query_filter=Filter(must=filters) if filters else None,
        )

        if results:
            top_result = results[0]
            return {
                "folder_path": top_result.payload["folder_path"],
                "score": top_result.score,
                "id": top_result.id,
            }
        return None
        
    except Exception as e:
        print(f"Error searching service entries: {str(e)}")
        return None

# --- Debug / CLI Test ---
if __name__ == "__main__":
    COLLECTION_NAME = "1"
    persona = globals.PERSONA_NAME
    
    # Get client once and reuse it
    client = get_service_client(persona)
    
    # Initialize collection if it doesn't exist
    init_service_collection(client, COLLECTION_NAME)

    # Create JSON structure
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    folder_path = os.path.join(project_root, "data", persona, "service_db", "entries")
    job_data_path = os.path.join(folder_path, "eb55be239029f4ad6489d9eeda6ef7b6", "job_data.json")
    job_data = json.load(open(job_data_path))

    # Print collection info
    collection_info = client.get_collection(COLLECTION_NAME)
    print(f"\nCollection info: {collection_info}")

    # Add test entry
    embeddings = {
        "answer_embedding": job_data["response"]["answer_embedding"],
        "question_embedding": job_data["query"]["query_embedding"]
    }
    add_service_entry(client, COLLECTION_NAME, embeddings, folder_path, job_data["uuid"])

    # Test search with different queries and vector names
    test_queries = [
        ("What is the capital of France?", "question_embedding"),
        ("I do not know the answer to that.", "answer_embedding"),
        (job_data["query"]["question"], "question_embedding"),
        (job_data["response"]["answer"], "answer_embedding")
    ]

    print("\nTesting searches:")
    for query, vector_name in test_queries:
        print(f"\nSearching with query: '{query}' using vector: {vector_name}")
        result = search_service_entry(client, COLLECTION_NAME, query, vector_name=vector_name)
        if result:
            print(f"Match found (score: {result['score']:.3f})")
            print(f"Folder: {result['folder_path']}")
        else:
            print("No match found")

    # Print all points in collection
    print("\nAll points in collection:")
    points = client.scroll(collection_name=COLLECTION_NAME)
    for point in points[0]:
        print(f"ID: {point.id}")
        print(f"Payload: {point.payload}")
        if point.vector:
            print(f"Vectors: {list(point.vector.keys())}")
        print("---")

    client.close()
