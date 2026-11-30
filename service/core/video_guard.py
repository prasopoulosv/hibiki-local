"""Whether a hosted run records a new answer as video.

Visitors' answers are recorded like anyone's, after two checks. Either way the
visitor still gets the text answer.

- The answer is checked with OpenAI's moderation model (free). Answers it flags for
  hate, harassment, sexual content, self-harm, graphic violence or illicit content
  aren't recorded. Plain "violence" is allowed: the interviews are about a war and
  the camps. If the check can't be made, nothing is recorded.
- If HIBIKI_HOSTED_VIDEO_QUEUE videos (3 by default) are already waiting, this one
  isn't recorded, so the GPU, which makes one at a time, never falls far behind.

Only hosted runs (HIBIKI_HOSTED=1) check; on this computer every answer is recorded.
"""

import os

import requests

from core.local_access import internal_headers

MODERATION_MODEL = "omni-moderation-latest"
NOT_RECORDED = {
    "harassment", "harassment_threatening", "hate", "hate_threatening", "illicit", "illicit_violent",
    "self_harm", "self_harm_instructions", "self_harm_intent", "sexual", "sexual_minors", "violence_graphic",
}


def hosted() -> bool:
    return os.environ.get("HIBIKI_HOSTED") == "1"


def videos_waiting(generation_url: str):
    """How many videos Generation has waiting or in progress, or None if it can't say."""
    try:
        response = requests.get(f"{generation_url}/queue_size", headers=internal_headers(), timeout=2)
        response.raise_for_status()
        return int(response.json()["waiting"])
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None


def reason_to_skip(answer: str, generation_url: str, *, client=None, waiting=videos_waiting):
    """None to record the answer; "busy" or "declined" (the page says it's text only)."""
    count = waiting(generation_url)
    if count is not None and count >= int(os.environ.get("HIBIKI_HOSTED_VIDEO_QUEUE") or 3):
        return "busy"
    try:
        if client is None:
            from core.rag import get_openai_client
            client = get_openai_client()
        result = client.moderations.create(model=MODERATION_MODEL, input=answer).results[0]
        flagged = {name for name, raised in result.categories.model_dump().items() if raised}
    except Exception as exc:  # Whatever went wrong, don't record what wasn't checked.
        print(f"[WARN] Couldn't check the answer before recording it, so it stays text only: {type(exc).__name__}")
        return "declined"
    if flagged & NOT_RECORDED:
        print(f"[INFO] Not recording an answer the moderation check flagged: {sorted(flagged & NOT_RECORDED)}")
        return "declined"
    return None
