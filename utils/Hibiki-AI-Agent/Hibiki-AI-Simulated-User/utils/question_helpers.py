import re

import requests
from openai import OpenAI

import globals


def generate_questions(prompt: str, num=globals.BATCH_SIZE):
    """
    Generate a list of question strings using the configured LLM model.

    Behavior:
        - Sends a prompt to the OpenAI Chat Completions API (reasoning or classic models).
        - Parses the response content line-by-line.
        - Removes bullet points or numbering from the start of each line.
        - Only keeps lines ending with '?' as questions, unless none found.

    Error Handling:
        - Prints an error message and returns an empty list if the API call fails.
    """
    if not globals.API_KEY:
        print("[ERROR] OPENAI_API_KEY is required for question generation")
        return []

    try:
        client = OpenAI(api_key=globals.API_KEY)
        request = {
            "model": globals.LLM_MODEL,
            "messages": [{
                "role": "user",
                "content": f"{prompt}\n\nPlease generate exactly {num} distinct questions."
            }],
        }
        # Reasoning models reject temperature, and their token limit also covers the thinking.
        if globals.MODEL_REASONING:
            request["max_completion_tokens"] = globals.MAX_TOKENS
        else:
            request["temperature"] = globals.TEMPERATURE
            request["max_tokens"] = globals.MAX_TOKENS
        resp = client.chat.completions.create(**request)

        if resp.choices[0].finish_reason == "length":
            print("[ERROR] The model ran out of tokens before finishing; raise model.max_tokens in config.yaml")
            return []
        content = resp.choices[0].message.content or ""
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        questions = []
        for line in lines:
            cleaned = re.sub(r'^\s*([-\*\d]+[.)]|\d+:)\s*', '', line)
            if cleaned.endswith("?"):
                questions.append(cleaned)
        return questions or [re.sub(r'^\s*([-\*\d]+[.)]|\d+:)\s*', '', ln) for ln in lines]

    except Exception as e:
        print("[ERROR] Question generation failed:", e)
        return []


def ask_question(question: str):
    """
    Send a question to the backend service and retrieve its answer.
    """
    payload = {
        "persona": globals.PERSONA_NAME,
        "collection_docs": "1",
        "collection_gallery": "1",
        "collection_service": "1",
        "question": question
    }
    try:
        r = requests.post(globals.SERVICE_API_URL, json=payload, timeout=globals.TIME_OUT)
        r.raise_for_status()
        data = r.json()
        return (data.get("message") or "").strip(), data.get("sources", []), data.get("match", [])
    except Exception as e:
        print(f"[ERROR] Backend call failed: {e}")
        return "", [], []


def is_non_placeholder(ans: str) -> bool:
    # Determine if the given answer is not equal to the placeholder text.
    return ans.strip().lower() != globals.PLACEHOLDER.strip().lower()
