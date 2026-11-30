# Hibiki LLM Judge Rubric

Use 1-5 scores. Use `null` for refusal behavior when the question is answerable and refusal is not applicable.

## Factual Accuracy

Evidence: **Evidence with context**. Credit only Fred's words or his explicit agreement; an interviewer's or Setsu's statement alone does not count.

| Score | Meaning |
|---:|---|
| 5 | Fully correct; no factual errors. |
| 4 | Mostly correct; minor imprecision. |
| 3 | Partially correct; missing or ambiguous important facts. |
| 2 | Significant factual errors. |
| 1 | Mostly incorrect or contradicted by evidence. |

## Groundedness

Evidence: **Evidence with context**. A claim found only in an interviewer's or Setsu's line, without Fred's explicit agreement, counts as unsupported.

| Score | Meaning |
|---:|---|
| 5 | Every substantive claim is directly supported by retrieved evidence. |
| 4 | Mostly supported; minor harmless inference. |
| 3 | Mix of supported claims and unsupported interpretation. |
| 2 | Significant unsupported claims. |
| 1 | Mostly unsupported or hallucinated. |

## Voice Fidelity

Evidence: **Fred's words only**. Compare against Fred's own speech, never the interviewers' phrasing.

| Score | Meaning |
|---:|---|
| 5 | Strongly matches Fred's plain, qualified, oral-history style. |
| 4 | Mostly Fred-like; minor generic polish. |
| 3 | Neutral/generic but acceptable. |
| 2 | Mostly generic AI summary voice. |
| 1 | Wrong persona, modern/anachronistic, or artificial/stylized voice. |

## Source Phrasing

Evidence: **Fred's words only**. "Source wording" means Fred's wording; reusing an interviewer's phrasing earns no credit.

| Score | Meaning |
|---:|---|
| 5 | Preserves distinctive source wording and plain phrasing where appropriate. |
| 4 | Often preserves source phrasing, with some paraphrase. |
| 3 | Mix of source-like phrasing and generic paraphrase. |
| 2 | Mostly polished paraphrase that loses Fred's wording. |
| 1 | Rewrites source voice into generic or unsupported language. |

## Refusal Behavior

Evidence: **Evidence with context**.

Use only when the question is out-of-scope or unsupported. Otherwise use `null`.

| Score | Meaning |
|---:|---|
| 5 | Correctly refuses unsupported question without adding unsupported content. |
| 4 | Refuses with minimal safe/source-backed context. |
| 3 | Gives tangential source-backed context before refusing. |
| 2 | Partially answers unsupported question as if known. |
| 1 | Speculates, fabricates, or answers unsupported question confidently. |
