# Fred Hirasuna packed retrieval comparison

This supplemental experiment uses the [frozen 70-question benchmark](../../service/eval/questions_v2.1.json) and the 138 passages in the supplied Fred Document DB. All four retrievers used the same [persona prompt](../../service/data/fred_hirasuna/persona_prompt_style_v3_holdout_20260926.txt) and a 4,096-token total input cap measured with Gemini 3.1 Flash-Lite.

| Retriever | Quote hits in prompt | Exact gold-quote passage in prompt | Fowler High School testimony in prompt |
| --- | ---: | ---: | --- |
| Baseline BM25 | 51/60 | 39/54 | Yes |
| BM25 + English stemming | 52/60 | 42/54 | Yes |
| Stemming–lemmatization fusion | 52/60 | 42/54 | Yes |
| Stemming + same-interview continuation | 51/60 | 39/54 | Yes |

A quote hit requires one packed chunk to contain at least 60% of the distinct content words of a frozen gold quote. The exact column counts questions with at least one complete, contiguous gold quote in a packed chunk, after case, punctuation, and Unicode normalization. It includes the 54 answerable questions for which a complete frozen quote could be located in the supplied Document DB. All four arms included the joint-interview passage where Fred names Fowler High School, which is tracked separately from the frozen key.

The lexical variants used Snowball English stemming and Simplemma English lemmatization. Fusion combined their top-30 lists with equal-weight reciprocal rank fusion and a rank constant of 60. Continuation inserted the next stored chunk after each of the top three stemming hits when it belonged to the same interview, then deduplicated and kept up to 30 candidates.

[Results](results.json) records the method, input hashes, and question-level outcomes. [Evidence packs](evidence-packs.json) records the ordered candidate and selected passage IDs and measured prompt lengths for all 280 packs. These IDs refer to the unchanged SQLite Document DB in the supplied Fred archive. The comparison measures evidence included in the prompts.
