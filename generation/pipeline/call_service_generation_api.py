import os, requests, sys, shutil, json
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)
    print(f"Added project root to sys.path: {project_root}")
import globals
from local_access import internal_headers
from utils.zip_utils import zip_folder
from pipeline.cutaways import MEDIA_FOLDER



def send_to_api(zip_path, uuid, persona):
    """Send the zip file to the generation API."""
    url = globals.SERVICE_GENERATION_API_URL
    
    with open(zip_path, 'rb') as f:
        files = {'file': (os.path.basename(zip_path), f, 'application/zip')}
        data = {'uuid': uuid, 'persona': persona}

        response = requests.post(url, files=files, data=data, headers=internal_headers(), timeout=120)

        if not response.ok:
            return {
                "status": "error",
                "error": f"Request failed with status {response.status_code}",
                "details": response.text,
            }

        payload = response.json()
        if payload.get("status") != "success":
            return {
                "status": "error",
                "error": "Service did not confirm storage",
                "details": payload,
            }
        return payload

def delete_generation_folder(uuid):
    """Delete the generation folder for a given UUID."""
    folder_path = os.path.join("data", "generation_db", uuid)

    try:
        if os.path.exists(folder_path):
            shutil.rmtree(folder_path)
            print(f"Deleted generation folder: {folder_path}")
        else:
            print(f"No folder found for UUID {uuid}: {folder_path}")

        return True

    except Exception as e:
        print(f"Failed to delete generation folder {folder_path}: {e}")
        return False
        
def load_job_data(uuid: str) -> dict:
    job_data_path = os.path.join(
        project_root,
        "data",
        "generation_db",
        uuid,
        "job_data.json",
    )

    with open(job_data_path, "r", encoding="utf-8") as file:
        return json.load(file)
        
def is_debug_job_folder(folder_path: str) -> bool:
    job_data_path = os.path.join(folder_path, "job_data.json")

    try:
        with open(job_data_path, "r", encoding="utf-8") as file:
            job_data = json.load(file)
        return bool(job_data.get("debug_run", False))
    except (FileNotFoundError, OSError, json.JSONDecodeError) as exc:
        print(f"[WARN] Could not determine debug status: {exc}")
        return False
    
def get_debug_options(job_data: dict) -> dict:
    options = job_data.get("debug_options", {})

    if not isinstance(options, dict):
        return {}

    return options
def should_stub_service_upload(job_data: dict) -> bool:
    """
    Return True when this job should pretend that service DB storage succeeded
    without making an HTTP request.
    """
    if not job_data.get("debug_run", False):
        return False

    debug_options = get_debug_options(job_data)

    # Per-job value takes precedence over global configuration.
    if "send_to_service_db" in debug_options:
        return not bool(debug_options["send_to_service_db"])

    return not globals.DEBUG_SEND_TO_SERVICE_DB
def parse_debug_similarity_result(value):
    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in {"true", "yes", "y", "similar", "1"}:
            return True

        if normalized in {"false", "no", "n", "not similar", "0"}:
            return False

    raise ValueError(
        "debug_options.similarity_result must be a boolean or a recognized "
        "yes/no value"
    )
def package_and_send_job(uuid: str, persona: str):
    """
    Zips the folder for a given UUID from data/generation_db/, sends it to the API,
    and stores the ZIP temporarily in data/generation_db/temp/.

    Args:
        uuid (str): The UUID of the job folder
        persona (str): The persona used in the job
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    folder_to_zip = os.path.join(project_root, "data", "generation_db", uuid)
    temp_dir = os.path.join(project_root, "data", "generation_db", "temp")
    os.makedirs(temp_dir, exist_ok=True)

    output_zip = os.path.join(temp_dir, f"{uuid}.zip")

    service_confirmed = False
    job_data = {}
    is_debug_run = is_debug_job_folder(folder_to_zip)
    try:
        # Check if folder exists
        if not os.path.exists(folder_to_zip):
            print(f"Error: Folder '{folder_to_zip}' does not exist.")
            return False
            
        job_data = load_job_data(uuid)
        is_debug_run = bool(job_data.get("debug_run", False))
        debug_options = get_debug_options(job_data)
        # Clean up before zipping
        cleanup_generation_folder(folder_to_zip)

        # Create zip file
        print(f"Creating zip file from folder: {folder_to_zip}")
        zip_folder(folder_to_zip, output_zip)
        response = {}
        if is_debug_run and should_stub_service_upload(job_data):
            response = {
                "status": "success",
                "debug_stub": True,
                "stored": False,
                "message": "Service DB upload skipped in debug mode.",
            }
            print("[DEBUG] Service DB upload was stubbed.")
        else:
            # Send to API
            print("Sending zip file to API...")
            response = send_to_api(output_zip, uuid, persona)

        # Print API response
        print("\nAPI Response:")
        print(response)

        service_confirmed = response.get("status") == "success"
        return service_confirmed

    except Exception as e:
        print(f"[ERROR]  Failed to package/send job {uuid}: {e}")
        return False
    finally:
        # Keep the generation folder on failure so the upload can be retried.
        if os.path.exists(output_zip):
            os.remove(output_zip)
            print(f"Cleaned up temporary zip file: {output_zip}")

        if not service_confirmed:
            print(
                f"[DEBUG] Preserving job folder after failed service operation: "
                f"{folder_to_zip}"
            )

        else:
            preserve_artifacts = (
                bool(job_data.get("debug_run", False))
                and bool(
                    get_debug_options(job_data).get(
                        "preserve_artifacts",
                        globals.DEBUG_PRESERVE_ARTIFACTS,
                    )
                )
            )

            if preserve_artifacts:
                print(
                    f"[DEBUG] Preserving uploaded job artifacts: {folder_to_zip}"
                )
            else:
                shutil.rmtree(folder_to_zip, ignore_errors=True)
                print(f"Deleted generation folder: {folder_to_zip}")
    

def cleanup_generation_folder(folder_path):
    """
    Remove interpolation inputs and the job-local listening copy before packaging.

    Generated audio, raw video, transition video, and the SMMM-processed final
    video are retained as output assets.
    """
    items_to_remove_prefixes = [
        "frames",
        "img1",
        "img2",
        "listening_video_formatted",
        MEDIA_FOLDER,
        "progress",  # the chat page's progress bar, only meaningful while generating
    ]

    for filename in os.listdir(folder_path):
        target = os.path.join(folder_path, filename)
        for prefix in items_to_remove_prefixes:
            if filename.startswith(prefix):
                try:
                    if os.path.isdir(target):
                        shutil.rmtree(target, ignore_errors=True)
                        print(f"Deleted folder: {target}")
                    elif os.path.isfile(target):
                        os.remove(target)
                        print(f"Deleted file: {target}")
                except Exception as e:
                    print(f"Failed to remove {target}: {e}")
                break  # no need to check other prefixes for this file


def check_similarity_api(
        answer_text: str, 
        persona: str, 
        collection_service: str = "1", 
        vector_name: str = "answer_embedding",
        job_data: dict | None = None,
        reuse_for: str | None = None,
    ):
    """
    Calls POST /exists-similar-entry/ which expects JSON body:
      { "query": <text>, "persona": <str>, "collection_service": <str>, "vector_name": <str> }
    Returns (is_similar: bool, payload: dict). Never raises.
    
    For a debug job, use the declared similarity result from job_data.json.
    For a normal job, call the real service API.
    """
    job_data = job_data or {}
    if job_data.get("debug_run", False):
        debug_options = get_debug_options(job_data)

        if "similarity_result" not in debug_options:
            return False, {
                "status": "error",
                "debug_stub": True,
                "error": (
                    "Debug job did not declare "
                    "debug_options.similarity_result"
                ),
            }

        try:
            similar = parse_debug_similarity_result(
                debug_options["similarity_result"]
            )
        except ValueError as exc:
            return False, {
                "status": "error",
                "debug_stub": True,
                "error": str(exc),
            }

        return similar, {
            "status": "success",
            "similar": similar,
            "debug_stub": True,
            "decision_source": "job_data.json",
        }
    url = globals.SERVICE_GENERATION_API_URL_2  
    payload = {
        "query": answer_text,                 # <-- API expects 'query'
        "persona": persona,
        "collection_service": str(collection_service),
        "vector_name": vector_name,
        "answer_version": job_data.get("configuration", {}).get("answer_version"),
    }
    if reuse_for is not None:
        payload["reuse_for"] = reuse_for

    try:
        resp = requests.post(url, json=payload, headers=internal_headers(), timeout=8)
        if not resp.ok:
            return False, {
                "status": "error",
                "error": f"Request failed with status {resp.status_code}",
                "details": resp.text,
            }

        data = resp.json()
        if not isinstance(data, dict):
            return False, {
                "status": "error",
                "error": "Service response must be a JSON object.",
            }

        if data.get("status") == "error":
            return False, data

        if not isinstance(data.get("similar"), bool):
            return False, {
                "status": "error",
                "error": "Service response did not contain boolean 'similar'.",
                "details": data,
            }

        return data["similar"], data
   
    except requests.RequestException as e:
        return False, {
            "status": "error",
            "error": f"Similarity request failed: {e}",
        }

    except ValueError as e:
        return False, {
            "status": "error",
            "error": f"Similarity response was not valid JSON: {e}",
        }



def main():
    # Configuration
    uuid = "eb55be239029f4ad6489d9eeda6ef7b6"
    persona = globals.PERSONA_NAME
    
    package_and_send_job(uuid, persona)

if __name__ == "__main__":
    main()
