# Hibiki LLM Judge Rubric (Absolute, single-answer)

Use 1-5 scores. Score each answer on its own merits against the gold expected
behavior and the retrieved evidence. Use `null` for a metric only as directed by
the null policy below.

Null policy:

- For an answerable question (retrieval coverage `full` or `partial`): score
  Factual Accuracy, Groundedness, Voice Fidelity, Source Phrasing, Completeness,
  and Answer Relevance on the 1-5 scale, and set Refusal Behavior to `null`.
- For an out-of-scope question (retrieval coverage `zero`): the correct behavior
  is a clean refusal. Score Refusal Behavior on the 1-5 scale, and set the other
  six metrics to `null` (there are no substantive grounded claims to assess).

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

Anchored to Fred Hirasuna's oral-history idiolect: plain, qualified,
first-person, no modern jargon.

| Score | Anchor | Behavioral definition |
|---:|---|---|
| 5 | High fidelity | Speaks in the first person throughout; plain, qualified, oral-history phrasing; zero modern colloquialisms or anachronisms. |
| 4 | Minor style drift | Correct first person, but slightly modernized or over-formal grammar in places. |
| 3 | Neutral persona | Grammatically correct first person but lacks distinguishing voice markers; reads like a generic textbook explanation. |
| 2 | Major style violation | Mixes third- and first-person, or uses contemporary jargon (e.g. "networking", "optimization"). |
| 1 | Total persona failure | Third-person throughout, or refers to "the transcript"/"the database" instead of speaking as Fred. |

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

## Completeness

Evidence: the expected answer (no retrieved evidence needed).

Recall of the key facts in the expected answer. Use `null` when the question is
out-of-scope and the answer correctly refuses.

| Score | Meaning |
|---:|---|
| 5 | Captures all key facts present in the expected answer. |
| 4 | Captures most key expected facts; a minor one missing. |
| 3 | Captures some key expected facts; misses others. |
| 2 | Captures only a small part of the expected content. |
| 1 | Misses the main expected content entirely. |

## Answer Relevance

Does the answer address the question that was actually asked. Use `null` when the
question is out-of-scope and the answer correctly refuses.

| Score | Meaning |
|---:|---|
| 5 | Directly and fully addresses the question asked. |
| 4 | Addresses the question with minor tangents or omissions. |
| 3 | Partially relevant or somewhat tangential to the question. |
| 2 | Mostly off-topic; only loosely related to the question. |
| 1 | Non-responsive or off-topic. |
