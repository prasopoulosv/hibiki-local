import os
import requests
import zipfile
import globals
from core.local_access import internal_headers

def zip_folder(folder_path, output_path):
    """Zip a folder and its contents."""
    with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, folder_path)
                zipf.write(file_path, arcname)

def send_to_api(zip_path, uuid, persona):
    """Send the zip file to the generation API."""
    url = "http://localhost:8000/upload-service-entry/"
    
    with open(zip_path, 'rb') as f:
        files = {
            'file': (os.path.basename(zip_path), f, 'application/zip')
        }
        data = {
            'uuid': uuid,
            'persona': persona
        }
        
        response = requests.post(url, files=files, data=data, headers=internal_headers())
        return response.json()

def main():
    # Configuration
    uuid = "2156562156721567216767"
    persona = globals.PERSONA_NAME
    output_zip = f"{uuid}.zip"
    
    # Construct the full path to the folder
    project_root = os.path.dirname(os.path.abspath(__file__))
    folder_to_zip = os.path.join(project_root, uuid)
    
    try:
        # Check if folder exists
        if not os.path.exists(folder_to_zip):
            print(f"Error: Folder '{folder_to_zip}' does not exist")
            return
        
        # Create zip file
        print(f"Creating zip file from folder: {folder_to_zip}")
        zip_folder(folder_to_zip, output_zip)
        
        # Send to API
        print(f"Sending zip file to API...")
        response = send_to_api(output_zip, uuid, persona)
        
        # Print response
        print("\nAPI Response:")
        print(response)
        
        # Clean up zip file
        os.remove(output_zip)
        print(f"\nCleaned up temporary zip file: {output_zip}")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        # Clean up zip file if it exists
        if os.path.exists(output_zip):
            os.remove(output_zip)

if __name__ == "__main__":
    main() 