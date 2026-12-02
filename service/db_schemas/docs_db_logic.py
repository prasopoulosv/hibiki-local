from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Distance, VectorParams
import numpy as np
import uuid
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import globals
from utils.embedding_utils import count_tokens, get_embedding
import json
from db_schemas.index_parts import restore_collection_indexes

# Get client and ensure DB path exists
def get_client_for_persona(persona: str):
    # Get the project root directory (two levels up from this file)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Create path in the data directory
    path = os.path.join(project_root, "data", persona, "docs_db")
    # Check if the data directory exists
    data_dir = os.path.join(project_root, "data")
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found at: {data_dir}")
    
    # Check if the persona directory exists
    persona_dir = os.path.join(project_root, "data", persona)
    if not os.path.exists(persona_dir):
        raise FileNotFoundError(f"Persona directory not found at: {persona_dir}")
    
    # Check if the docs_db directory exists
    if not os.path.exists(path):
        raise FileNotFoundError(f"Database directory not found at: {path}")
    
    restore_collection_indexes(path)
    return QdrantClient(path=path)

# Get client and create DB path if it doesn't exist
def get_or_create_client_for_persona(persona: str):
    # Get the project root directory (two levels up from this file)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Create path in the data directory
    path = os.path.join(project_root, "data", persona, "docs_db")
    
    # Create all directories if they don't exist
    os.makedirs(path, exist_ok=True)
    restore_collection_indexes(path)
    return QdrantClient(path=path)

# Create collection if not exists
def init_collection_if_missing(client, collection_name: str):
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=globals.EMBEDDING_DIM, distance=Distance.COSINE),
        )

# Add entry if not duplicate and under token limit
def add_entry(client, collection_name, embedding, text, source, max_entry_characters_limit, duplicate_threshold = 0.999):
    characters = len(text)
    if characters > max_entry_characters_limit:
        print(f"Entry exceeds max entry characters limit ({characters} > {max_entry_characters_limit}), skipping.")
        return

    # Only check for duplicates if we have entries in the collection
    total_entries = client.count(collection_name, exact=True).count
    if total_entries > 0:
        # Search for duplicates using search (query_points requires more complex setup)
        search_result = client.search(
            collection_name=collection_name,
            query_vector=embedding,
            limit=1,
            score_threshold=duplicate_threshold
        )
        
        if search_result and search_result[0].score >= duplicate_threshold:
            print(f"Duplicate detected (score: {search_result[0].score:.3f}), skipping.")
            return

    # Calculate tokens for the entry
    tokens = count_tokens(text)

    # Add the entry
    client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding,
                payload={"text": text, "source": source, "tokens": tokens},
            )
        ]
    )
    print(f"Added entry: {text[:50]}...")

# Query similar entries within remaining response token budget
def query_similar(client, collection_name, query_embedding, remaining_response_token_limit, top_k=globals.DOCS_DB_TOP_K, score_threshold=globals.DOCS_DB_MIN_SCORE):
    total_available = client.count(collection_name, exact=True).count
    if total_available == 0:
        return []

    # Build search kwargs — use Qdrant's built-in score threshold filtering
    kwargs: dict = {
        "collection_name": collection_name,
        "query_vector": query_embedding,
    }
    if score_threshold is not None:
        kwargs["score_threshold"] = float(score_threshold)
    # Qdrant search requires a limit. None means all currently available rows.
    kwargs["limit"] = total_available if top_k is None else min(int(top_k), total_available)

    results = client.search(**kwargs)

    selected_chunks = []
    total_tokens = 0

    for r in results:
        chunk_tokens = r.payload["tokens"]
        if remaining_response_token_limit is not None and total_tokens + chunk_tokens > remaining_response_token_limit:
            # A large high-ranked chunk should not prevent smaller relevant
            # chunks later in the ranked list from fitting the budget.
            continue

        # Include entire payload + score
        selected_chunks.append({
            **r.payload,
            "score": r.score
        })
        total_tokens += chunk_tokens

    return selected_chunks

# Function to inspect all entries in the collection
def inspect_collection(client, collection_name: str):
    total = client.count(collection_name, exact=True).count
    print(f"\nCollection '{collection_name}' has {total} entries:")
    
    if total > 0:
        # Get all points in the collection
        points = client.scroll(
            collection_name=collection_name,
            limit=total,
            with_payload=True,
            with_vectors=False
        )[0]  # scroll returns (points, offset)
        
        for i, point in enumerate(points, 1):
            print(f"\nEntry #{i}:")
            print(f"ID: {point.id}")
            print(f"Text: {point.payload['text']}")
            print(f"Source: {point.payload['source']}")
            print(f"Tokens: {point.payload['tokens']}")

# Function to delete all entries from a collection
def delete_all_entries(client, collection_name: str):
    try:
        # Get all points in the collection
        points = client.scroll(
            collection_name=collection_name,
            limit=1000,  # Adjust if you have more entries
            with_payload=False,
            with_vectors=False
        )[0]  # scroll returns (points, offset)
        
        # Delete each point by ID
        for point in points:
            client.delete(
                collection_name=collection_name,
                points_selector=[point.id]
            )
        print(f"Deleted {len(points)} entries from collection '{collection_name}'")
    except Exception as e:
        print(f"Error deleting entries: {e}")
        raise

# Function to populate database from JSON file
def populate_from_json(client, collection_name: str, json_file_path: str):
    try:
        # Ensure collection exists
        init_collection_if_missing(client, collection_name)
        
        # Read the JSON file
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"Found {len(data)} entries in JSON file")
        
        # Add each entry to the database
        for entry in data:
            # Convert embedding string to list of floats
            embedding = [float(x) for x in entry["Embedding"].strip('[]').split(',')]
            
            # Add entry to database
            add_entry(
                client=client,
                collection_name=collection_name,
                embedding=embedding,
                text=entry["Chunk"],
                source=entry["Source"],
                max_entry_characters_limit=globals.DOCS_DB_MAX_CHARACTERS_PER_ENTRY
            )
        
        print(f"Successfully populated database with {len(data)} entries")
        return True
    except Exception as e:
        print(f"Error populating database: {e}")
        return False

def scroll_all_chunks(client, collection_name: str) -> list[dict]:
    total = client.count(collection_name, exact=True).count
    if total == 0:
        return []
    points = client.scroll(
        collection_name=collection_name,
        limit=total,
        with_payload=True,
        with_vectors=False
    )[0]
    return [{"text": p.payload["text"], "source": p.payload["source"], "tokens": p.payload["tokens"]} for p in points]

def query_all_above(client, collection_name, query_embedding, score_threshold=None, limit=None) -> list[dict]:
    """Return all chunks above score_threshold, optionally capped at limit, without token budget filtering."""
    total_available = client.count(collection_name, exact=True).count
    if total_available == 0:
        return []

    kwargs: dict = {
        "collection_name": collection_name,
        "query_vector": query_embedding,
    }
    if score_threshold is not None:
        kwargs["score_threshold"] = float(score_threshold)
    # Qdrant search requires a limit. None means all currently available rows.
    kwargs["limit"] = total_available if limit is None else min(int(limit), total_available)

    results = client.search(**kwargs)
    return [
        {"text": r.payload["text"], "source": r.payload["source"], "tokens": r.payload["tokens"], "score": r.score, "rank": i + 1}
        for i, r in enumerate(results)
    ]

def query_database(persona: str, collection_name: str, query: str, remaining_response_token_limit: int | None, top_k: int = globals.DOCS_DB_TOP_K, score_threshold: float = globals.DOCS_DB_MIN_SCORE):
    """
    Query the database for similar entries to the given query.

    Args:
        persona: The persona name (e.g., "fred_hirasuna")
        query: The query text to search for
        collection_name: Name of the collection to query (default: "my_embeddings")
        remaining_response_token_limit: Maximum tokens for the response (default: 2000)
        top_k: Number of maximum results to consider within the budget (default: from globals.DOCS_DB_TOP_K)
        score_threshold: Minimum similarity score to include a chunk (default: from globals.DOCS_DB_MIN_SCORE)

    Returns:
        List of similar entries with their text, source, and token count
    """
    client = get_client_for_persona(persona)
    try:
        query_emb = get_embedding(query)
        return query_similar(
            client,
            collection_name,
            query_emb,
            remaining_response_token_limit,
            top_k=top_k,
            score_threshold=score_threshold,
        )
    finally:
        client.close()

# MAIN TEST BLOCK
if __name__ == "__main__":
    persona = globals.PERSONA_NAME
    query = "What is the capital of France?"
    remaining_response_token_limit = 2000
    COLLECTION_NAME = "1"

    # Query the database
    results = query_database(persona, COLLECTION_NAME, query, remaining_response_token_limit)
        # Print results
    print(f"\nSelected {len(results)} result(s) for persona '{persona}' (within remaining token budget: {remaining_response_token_limit})")
    for i, r in enumerate(results):
        print(f"\n#{i+1} ({r['tokens']} tokens)")
        print(f"Text: {r['text']}")
        print(f"Source: {r['source']}")
        print(f"Score: {r['score']:.3f}")
