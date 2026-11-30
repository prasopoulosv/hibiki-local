# Tone keyness: locked analysis rules

Written 2026-09-24, before any tone labels were collected. Run
`eval/tone_keyness.py` once under these rules; its output is final. A later
change needs a new dated section stating the change and the reason.

## Why

A quote-citation audit (`eval/tone_evidence.py`, 2026-09-24) could not
separate real tone descriptors from decoys: the model found verbatim support
for 3 of 5 decoys ("melodramatic", "boastful", "whimsical"), sometimes with
the same quote it used for a real descriptor. Existence of a supporting quote
is not evidence of tone. This procedure instead asks whether a descriptor
applies to the persona's speech **more often than to the model's default
answers**, the same contrast the phrase keyness uses.

## Passages

- **Persona:** Fred's turns from the raw transcripts (`core/speakers.py`,
  page footers removed), concatenated and cut into consecutive windows of W
  words.
- **Reference:** the fresh bare-prompt answers
  `eval/reference_bare_20260924_175544.json`, refusals excluded,
  concatenated and cut the same way.
- **W** = the median reference-answer length in words (42): tone is judged at
  the size of the answers the guidance has to shape.
- From each corpus, sample 120 windows without replacement
  (`random.Random(0)`), and split them into set A (first 60) and set B
  (last 60). A derives candidates; B tests them. No window is in both.

## Stage 1: derive candidates (set A, open labels)

- The model labels each window, blind to its source, with 1-3 short tone
  descriptors.
- One canonicalization call merges synonyms into canonical descriptors,
  mapping every raw label; it may not invent descriptors that no label
  expresses. The mapping is saved for audit.
- For each canonical descriptor: one-sided Fisher's exact test on the number
  of persona vs reference windows carrying it, candidates restricted by
  Tarone (1990), Benjamini-Hochberg FDR at 0.05. Significant descriptors are
  **derived candidates**.

## Stage 2: test (set B, closed ratings)

- Descriptors tested: derived candidates, the seven tone descriptors in the
  pipeline's `persona_prompt.m.txt` (confirmatory, as with phrases), and five
  decoys fixed in advance: boastful, flamboyant, melodramatic, pompous,
  whimsical.
- The model rates each window, blind to its source, with true/false for
  every descriptor (descriptor order shuffled per window).
- One-sided Fisher's exact test per descriptor (persona more often than
  reference), Benjamini-Hochberg FDR at 0.05 across all descriptors tested,
  decoys included.
- A descriptor passes when significant. Effect size: the two proportions and
  their difference, reported.

## Quality gate

If any decoy passes, the run is flagged unreliable and its descriptors are
not used automatically.

## Output

The tone list is the non-decoy descriptors that pass Stage 2. Labels, ratings,
the canonicalization map, and every test are saved.

## Known limits

- One model (`gpt-5.6-luna`) labels and rates; it also generated the
  reference answers. Its biases apply to both corpora alike, since it cannot
  see which corpus a window came from, but a transcription artifact (OCR
  splits, "(pause)") may reveal a persona window.
- Rating all descriptors in one call can spread one impression across
  descriptors (halo); this affects both corpora alike.
- Persona text is the same two interviews used everywhere else.
