# Mikis retrieval comparison

The hybrid retrieved and packed the original audit's cited passage for seven of nine answerable pilot questions. BM25 retrieved six and dense retrieval retrieved four. All three methods used a top-30 candidate limit and a 4,096-token budget for stored passage bodies.

The hybrid recovered four prior misses and dropped the birthplace passage. The two Axion Esti questions share one passage. Counting distinct cited passages gives four of eight with dense retrieval, five of eight with BM25 and six of eight with fusion. All three methods missed the August 1969 resistance passage. [Per-question rankings](ranks-and-packing.csv)

The dense arm replays the audit's saved ranks and reproduces all ten original packed contexts in order. BM25 searches the existing passage text and headers for all 24,164 indexed passages using accent-folded Greek. The hybrid combines the top 30 from each method using equal-weight reciprocal rank fusion. Hybrid ranks apply to that combined pool.

The results measure retrieval of designated passages in the development set. Fresh answer generations and independent Greek-reader ratings are pending. Split questions by evidence family before tuning retrieval. The held-out questions and coordinator materials are stored locally under `.hibiki/research/mikis-next-stage/`.

## Reproduce the development run

Use the Service virtual environment. From the repository root, restore the indexed collection if needed, then run the comparison and prepare the generation requests.

```bash
python -m service.db_schemas.index_parts restore service/data/mikis_theodorakis/docs_db/collection/1/storage.sqlite.parts.json
service/.venv/bin/python research/mikis-next-stage/compare.py
service/.venv/bin/python research/mikis-next-stage/generate_comparison.py prepare
```

The comparison checks the collection against the built corpus and uses the original audit bundle for the questions, dense rankings and reference passage IDs. It writes working files under `.hibiki/research/mikis-next-stage/development/`. The preparation step creates 60 requests across three retrieval methods and two archived prompt variants, and checks all 20 dense prompt hashes against the original audit.

Run `generate_comparison.py generate` with the same interpreter to collect answers from Gemini using the configured runtime key. Each completed answer is saved and checked against its request hash when resuming. Run `generate_comparison.py review` after completion to build separate blind-review packets. Give the readers Stage 2 after both Stage 1 forms are returned. Keep the answer identities with the coordinator through adjudication.
