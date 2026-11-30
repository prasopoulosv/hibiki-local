# Hibiki-AI Utils

Utility scripts for the Hibiki-AI project — database preprocessing, embedding generation, and the simulated user agent.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Structure

```
Hibiki-AI-Database-Helpers/
  docs_db/
    primary_data/         # Source PDFs; extracted TXT files go in TXT_Data/
    preproccesing/        # Scripts to process data and generate embeddings
    processed_data/       # Output JSON/CSV from inspect_embeddings.py

Hibiki-AI-Agent/
  Hibiki-AI-Simulated-User/   # Agent that generates test questions against the live pipeline
```

## Preprocessing Pipeline

Chunking reads the persona's `persona_meta.json` (in `service/data/<persona>/`, written when you create a persona on the Hibiki page): the transcripts folder, which speaker labels are the persona, the interviewer, and anyone else, and the persona's name. Each interviewer question is kept with the answers that follow it. Citations, file order, and each file's format come from `sources.json` in the transcripts folder (`[{"file": "interview.txt", "source": "citation", "format": "interview"}]`). Formats: `interview` (default; each question kept with its answers) and `speech` (a talk, lecture, or panel; chunks follow speaker turns and long turns are split). Unlisted files are read as interviews and cited by name; transcripts with no speaker labels are chunked as plain paragraphs.

Run these in order from `docs_db/preproccesing/`:

```bash
# 1. Convert PDFs to TXT
python pdf_to_text.py

# 2. Chunk text and generate embeddings → Primary_Database/context_embeddings.pkl
#    (add --json-dir DIR to also write the chunks_embeddings.json the Service loads,
#     --persona NAME for a persona other than the Service's configured one,
#     --dry-run to only report the chunk count)
python create_embeddings.py

# 3. Convert pickle to JSON/CSV → processed_data/
python inspect_embeddings.py
```
