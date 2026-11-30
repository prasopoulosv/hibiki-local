# Hibiki-AI Service Pipeline

> 🎥 The service pipeline of Hibiki-AI that serves generated context to the client.
---

![Pipeline Diagram Placeholder](diagram.png)
*Figure: The Hibiki-AI system*

Part of [Hibiki](../README.md). To run the whole system, use `python hibiki.py` from the repo root.

---

## 🧠 Overview

The service pipeline consists of two primary components:

- `api_client.py` – A FastAPI server (port 5002) that the chat page calls. It answers questions and sends video requests to the Generation Pipeline.
- `api_generation.py` – A FastAPI server (port 8000) where the Generation Pipeline sends each finished video, which it records in the Service DB.

---

## 🚀 Getting Started

### 🔧 Installation

```bash
# 1. Install package manager (uv)
pip install uv

# 2. Create a virtual environment and install dependencies
uv sync
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
```
---

## ⚙️ Running the System

Before you run the system you need initialize the DBs.

See README in *db_initializations* for more details.

Once DBs are initialized you need to launch two components in **separate terminals**:

### Terminal 1 – Answer API

```bash
python api_client.py
```

This api is serving the Client and sending requests to the Generation Pipeline.

---


## 📬 Submitting a Query

You can create a job by sending a POST request to:

```
POST http://localhost:5002/api/chat/
```

### 🧾 Sample JSON Payload

```json
{
  "persona": "fred_hirasuna",
  "collection_docs": "1",
  "collection_gallery": "1",
  "collection_service": "1",
  "question": "What was life like at Gila River?"
}
```

This will:

- Generate a RAG response and check if a similar entry exists in service db
- If yes, it will serve it
- If not, it will submit a ZIP job request to Generation Pipeline and serve a "placeholder" entry
- Return an encrypted video path for the Client's secondary streaming request

---
### Terminal 2 – Generation callback API

```bash
python api_generation.py
```
This api is serving the Generation Pipeline updating service db when needed.

---

This will:

- Create a folder in `entries/{uuid}`
- Save the json file and generated context
- Register an entry in service db
- Return a completed signal

Only Hibiki's own parts may call this endpoint: send the `X-Hibiki-Internal`
header with the value of `HIBIKI_INTERNAL_TOKEN` from the repo's `.env`. The
answer API takes requests from the chat page only, and only JSON posts; see
`core/local_access.py`.

Set `HIBIKI_VIDEO_PATH_KEY` to a Fernet key when running multiple API workers
or when encrypted video paths must remain valid across Service restarts. A
single-worker development server generates an in-memory key when it starts.

---

## ⚙️ Tech Stack

- Python 3.10+
- FastAPI

## 🧠 Suggestions

- Use Python 3.10+ for best compatibility.

---
