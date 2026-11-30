import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from db_schemas.service_db_logic import get_or_create_service_client, init_service_collection
import globals

if __name__ == "__main__":
    print(f"Current Working Directory: {os.getcwd()}")
    
    persona = globals.PERSONA_NAME
    COLLECTION_NAME = "1"

    # Get the project root directory (two levels up from this file)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Get the client and initialize the collection
    client = get_or_create_service_client(persona)
    init_service_collection(client, COLLECTION_NAME)
    print(f"Service collection '{COLLECTION_NAME}' initialized successfully!")
    client.close()
    print("Client closed properly.")