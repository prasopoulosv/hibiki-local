import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from db_schemas.gallery_db_logic import populate_gallery_from_json
import globals

if __name__ == "__main__":
    
    persona = globals.PERSONA_NAME
    COLLECTION_NAME = "1"

    # Get the project root directory (two levels up from this file)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    # Path to the JSON file
    print(f"Current Working Directory: {os.getcwd()}")
    print(f"Project Root: {project_root}")
    json_path = os.path.join(project_root, "db_initializations", "gallery_db", "processed_data", "images.json")
    image_folder = os.path.join(
        project_root, "db_initializations", "gallery_db", "processed_data", "images"
    )
    print(f"JSON path: {json_path}")
    print(f"Image folder: {image_folder}")
    populate_gallery_from_json(persona, COLLECTION_NAME, json_path, image_folder)
