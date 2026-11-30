import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from db_schemas.docs_db_logic import get_or_create_client_for_persona, inspect_collection, populate_from_json, init_collection_if_missing
import globals

def initialize_database(persona: str, collection_name: str, json_file_path: str):
    """
    Initialize the database with data from a JSON file.
    
    Args:
        persona: The persona name (e.g., "fred_hirasuna")
        collection_name: The name of the collection to create/use
        json_file_path: Path to the JSON file containing the data
    """
    # Get client and ensure collection exists
    client = get_or_create_client_for_persona(persona)
    init_collection_if_missing(client, collection_name)
    
    # Inspect current state of the collection
    print("\nInitial state of collection:")
    inspect_collection(client, collection_name)
    
    # Populate database from JSON
    if populate_from_json(client, collection_name, json_file_path):
        print("\nFinal state of collection:")
        inspect_collection(client, collection_name)
    else:
        print("Failed to populate database from JSON file")

if __name__ == "__main__":
    # Configuration
    persona = globals.PERSONA_NAME
    COLLECTION_NAME = "1"
    
    # Get the project root directory (one level up from this file)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Path to the JSON file
    print(f"Current Working Directory: {os.getcwd()}")
    print(f"Project Root: {project_root}")
    json_file_path = os.path.join(project_root, "docs_db", "processed_data", "chunks_embeddings.json")
    print(f"JSON File Path: {json_file_path}")
    
    # Initialize the database
    initialize_database(persona, COLLECTION_NAME, json_file_path)