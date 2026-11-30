# Register features: locked analysis rules

Written 2026-09-24, before any feature was computed. Run
`eval/register_features.py` once under these rules; its output is final. A
later change needs a new dated section stating the change and the reason.

## Why

Tone keyness (`eval/tone_keyness.py`) found one distinctive descriptor,
"conversational" (Fred 59/60 passages, default model 34/60), which is true
but too vague to instruct a model. Biber (1988), *Variation across Speech and
Writing*, identifies countable features that separate spoken, involved
language from written, informational language (his Dimension 1). This
measures those features in Fred's speech and in the model's default answers,
so the prompt can state concrete targets.

## Corpora

- **Persona:** Fred's turns from the raw transcripts (`core/speakers.py`,
  page footers removed).
- **Reference:** the fresh bare-prompt answers
  `eval/reference_bare_20260924_175544.json`, refusals excluded.
- Both are cut into consecutive windows of W = 42 words (the median reference
  answer), the same units as tone keyness; every window is used.

## Features (fixed list; word lists in the script)

Rates are per 100 words unless stated. Involved / spoken features (Biber's
Dimension 1 positive pole):

1. Contractions (`n't`, `'s`, `'re`, `'ve`, `'ll`, `'d`, `'m`)
2. First-person pronouns (I, me, my, mine, myself, we, us, our, ours, ourselves)
3. Private verbs (think, guess, know, feel, suppose, believe, remember, mean, wonder, forget)
4. Hedges (maybe, probably, perhaps, sort of, kind of, about, almost, something like)
5. Discourse particles (well, now, anyway, oh, yeah, so, you know, see)
6. Emphatics (really, just, a lot, so much, for sure, sure, very)
7. Sentence-initial coordinators: share of sentences starting with And, So, But, or Then

Informational / written features (negative pole):

8. Mean word length in letters
9. Nominalizations (words ending -tion, -sion, -ment, -ness, -ity; at least 7 letters)
10. Type-token ratio of the window (all windows have the same length, so it is comparable)

Sentence level:

11. Sentence length in words, from terminal punctuation (. ? !), compared over
    all sentences rather than windows.

## Test

- Two-sided Mann-Whitney U per feature (persona windows vs reference windows;
  sentences for feature 11), Benjamini-Hochberg FDR at 0.05 across the 11.
- Effect size: rank-biserial correlation; medians and means reported.
- A feature is **distinctive** when significant. Distinctive features become
  prompt targets stated as Fred's mean rate, in the direction of the difference.

## Known limits

- Fred's punctuation was added by transcribers, so sentence length (11) and
  sentence starts (7) partly reflect transcription conventions.
- Word lists are fixed approximations of Biber's categories without a
  part-of-speech tagger ("so" and "about" are counted in every use).
- OCR word splits are rejoined before counting (as in `style_keyness.py`).

## Change 2026-09-24: standard implementation of Biber's features

**What changed.** The hand-built word lists above were replaced by pybiber
0.3.1 (Brown; MIT license; https://github.com/browndw/pybiber), which
implements Biber's (1988) 67 features with spaCy `en_core_web_sm` 3.8.0
part-of-speech tagging and dependency parsing. The hand-list run
(`register_features_20260924_181224`) is kept as a pilot.

**Why.** The hand lists approximated Biber's categories without grammar
(possessive `'s` counted as a contraction; every "so" counted as a
particle). pybiber follows Biber's definitions and is citable and
reproducible. Discourse markers are interpreted with Schiffrin (1987).

**Rules for the pybiber run (fixed before running it):**

- Corpora as above; OCR splits rejoined in the text before tagging.
- Units: consecutive windows of 200 words. pybiber normalizes counts per
  1,000 tokens and computes moving-average type-token ratio (MATTR,
  Covington & McFall 2010) over 100-token windows, so units need at least 100
  tokens; 200 is twice that and keeps about 60 units per corpus.
- **Primary test (one test):** Biber's Dimension 1 (involved vs.
  informational production), scored with pybiber's `mda_biber` (Biber's 1988
  loadings, |loading| > 0.35, features z-scored over the pooled windows).
  Two-sided Mann-Whitney U, Fred vs default model, alpha = 0.05.
- **Feature detail:** all 67 features, two-sided Mann-Whitney U, BH-FDR 0.05.
- **Prompt targets:** significant features that load on Dimension 1
  (|loading| > 0.35), stated as Fred's rate per 1,000 words in the direction
  of the difference.
- **Spot check:** contraction, first-person pronoun, and discourse-particle
  counts on 5 windows are compared by hand with pybiber's output and
  reported.
