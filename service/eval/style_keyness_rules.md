# Style keyness: locked analysis rules

## How these rules were developed (2026-09-24)

The rules below were built while inspecting pilot results, then fixed before
the confirmatory data existed:

1. Pilot A: persona vs the 59 bare answers of the canonical run. Changes made
   after seeing it: equal-size corpus parts instead of whole turns/answers
   (whole units made the long AI answers look richer in every phrase);
   phrases up to 5 words (4 missed "as a matter of fact"); OCR rejoining;
   proposed-and-confirmed phrases kept even when they are single words
   ("then").
2. Pilot B: the same, plus 200 bare answers to stress questions sampled with
   seed 0 (`eval/reference_bare_20260924_174434.json`). Change made after
   seeing it: the exploratory pass surfaced topic words ("kids", "time",
   "called"), which keyness detects alongside style ("aboutness", Scott 1997),
   so exploratory hits are now reported but no longer enter the prompt.
3. Confirmatory run: the rules below, run once on a fresh reference set of
   200 bare answers to stress questions not used in either pilot. Its output
   is final; any later change needs a new dated section here.

Fred's own speech cannot be refreshed (two interviews exist), so the persona
corpus is the same in the pilots and the confirmatory run.

## Corpora

- **Persona:** Fred Hirasuna's turns parsed from the two raw transcripts in
  `utils/.../TXT_Data/` with `core/speakers.py`; page footers removed;
  OCR word splits rejoined (a pair of tokens is joined when together they form
  a whole word in the MiniLM WordPiece vocabulary and at least one is not a
  word on its own).
- **Interviewers:** interviewer turns from the same transcripts.
- **Reference (default model style):** bare-prompt answers, refusals excluded,
  to 200 questions from `service/data/fred_hirasuna/fred_hirasuna_1000_unlabeled_stress_qa.jsonl`
  (20 per topic, `random.Random(1)`, excluding every question used in pilot B),
  answered with the same bare prompt, model, and retrieval settings as the
  eval. The pilot reference answers are not used. The held-out set
  `questions_v3.json` is not used, so it stays a clean test of the resulting
  prompt.

## Tests

- **Frequency keyness:** one-sided log-likelihood G2 (Dunning 1993; Rayson &
  Garside 2000), persona rate higher than reference.
- **Dispersion keyness:** one-sided Fisher's exact test on the number of
  corpus parts containing the phrase (Egbert & Biber 2019), both corpora cut
  into consecutive equal-size parts (Gries 2008) whose size is the median
  reference-answer length in tokens.
- **Interviewer check:** the frequency test reversed (interviewers higher
  than persona).
- **Correction:** Benjamini-Hochberg FDR at alpha = 0.05 (Benjamini &
  Hochberg 1995), applied separately within each mode below.
- **Effect size:** Log Ratio (Hardie 2014), reported, not thresholded.

## Modes

- **Exploratory:** every n-gram of 1-5 words in the persona corpus whose
  smallest achievable dispersion p-value is below alpha (Tarone 1990).
- **Confirmatory:** the quoted phrases in the STYLE_GUIDANCE blocks of
  `data/fred_hirasuna/persona_prompt.txt` and `persona_prompt.m.txt`.

## Selection

A phrase passes when both keyness tests are significant and the interviewer
check is not. The style list holds exactly the confirmatory phrases that pass:
style hypotheses proposed by the LLM meta-prompter and upheld by the tests.
Exploratory hits are reported as a descriptive finding and do not enter the
prompt, because they mix style with topic words.
