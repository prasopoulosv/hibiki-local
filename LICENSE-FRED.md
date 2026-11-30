# License for Fred Hirasuna's material

Hibiki's code is under Apache-2.0 (see [LICENSE](LICENSE)). The files listed
below are not. They hold Fred Hirasuna's interviews, voice and face, and are
licensed under
[Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)](https://creativecommons.org/licenses/by-nc-nd/4.0/).

Copyright © TODO: copyright holder

In short (the license itself is what counts): you may copy and share these
files unchanged, with credit, for non-commercial purposes. You may not sell
them or share changed versions. Like every Creative Commons license, it gives
no rights to Fred Hirasuna's name, face or voice beyond copyright.

Credit: Hirasuna, F. (1980, December 19). Oral history interview. Success
Through Perseverance, Special Collections Research Center, Henry Madden
Library, California State University, Fresno. (ddr-csujad-8-88). Hirasuna, F.,
& Hirasuna, S. (1999, January 13). Fred & Setsu Hirasuna interview [conducted
by I. Taniguchi]. JACL-CCDC Japanese American Oral History Collection, Special
Collections, Henry Madden Library, California State University, Fresno. With
thanks to the Hirasuna family.

## Files covered

Interviews:

- `utils/Hibiki-AI-Database-Helpers/docs_db/primary_data/TXT_Data/` (the two interview transcripts)
- `utils/Hibiki-AI-Database-Helpers/docs_db/processed_data_qa/` (the transcripts split into chunks)
- `service/db_initializations/docs_db/processed_data/` (the same chunks, for building the database)
- `service/data/fred_hirasuna/docs_db/` (the chat database built from the chunks)
- `service/data/fred_hirasuna/*.record.json` (quotes kept as evidence for the persona prompt)
- `service/data/fred_hirasuna/fred_hirasuna_1000_unlabeled_stress_qa.jsonl` (test questions with quoted answers)
- `service/eval/questions*.json` (evaluation questions with quoted answers)

Voice and face:

- `client/public/image/persona.jpg`
- `client/public/video/Fred_*.mp4`
- `generation/data/generation_db/driving_samples/fred_hirasuna/`
- `generation/debug_fixtures/fallback_*`
- `service/data/fred_hirasuna/placeholders/final_video.mp4`
