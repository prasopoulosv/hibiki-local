"""Ask Generation how far along an answer's video is, for the chat page's progress bar."""

import requests

from core.local_access import internal_headers


def generation_progress(base_url: str, job_uuid: str, get=requests.get) -> dict:
    """Progress of a generation job for the chat page.

    Returns {"progress": 0-1, "waiting": bool} while the job is queued or running,
    {"gone": True} once Generation no longer has it (it failed, was dropped as a
    duplicate, or Generation restarted) and {} when Generation can't be asked.
    """
    try:
        response = get(f"{base_url}/job_status/{job_uuid}", timeout=2, headers=internal_headers())
        if response.status_code == 404:
            return {"gone": True}
        if response.status_code != 200:
            return {}
        data = response.json()
        if not isinstance(data, dict):
            return {}
        return {
            "progress": float(data.get("progress") or 0.0),
            "waiting": data.get("status") == "waiting",
        }
    except (requests.RequestException, ValueError, TypeError):
        return {}
