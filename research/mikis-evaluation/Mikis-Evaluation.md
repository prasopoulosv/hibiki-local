---
title: "Mikis Theodorakis persona evaluation"
lang: en
---

::: {.page .cover}

<div class="eyebrow">HIBIKI · GREEK TEXT EVALUATION</div>

# Mikis Theodorakis<br>persona evaluation

<div class="subtitle">Retrieval, claim support and the decision to activate a revised prompt</div>

<div class="rule"></div>

The locally activated prompt raised the blinded rubric mean from **3.71 to 4.62** with the same page-plus-passage evidence and Gemini 3.5 Flash Lite settings. It answered more of the supported questions, preserved speaker attribution and passed all three abstention controls in the rebuilt benchmark.

<div class="kpis">
<div><strong>4.62 / 5</strong><span>Rubric mean · from 3.71</span></div>
<div><strong>0.841</strong><span>Gold-answer recall · from 0.636</span></div>
<div><strong>1 / 11</strong><span>Over-refusals · from 4 / 11</span></div>
</div>

## Executive summary

- **Retrieval improved when full pages were available.** Complete-witness coverage rose from **5/11 to 9/11** on the rebuilt questions. With the previous prompt held fixed, gold-answer recall rose from **0.500 to 0.636**.
- **The first prompt candidate improved coverage but introduced errors.** It reached **0.841** gold-answer recall and **0.915** faithfulness, with two confirmed speaker-attribution errors.
- **The installed prompt retained the coverage gain and restored measured faithfulness.** Both reviewers supported the substantive claims in all ten answerable responses that made claims. The installed prompt passed **3/3** abstention controls and made **zero confirmed speaker errors**.
- **Two gaps remain.** Grounding precision reached **0.825**, below Fred’s **0.899** descriptive reference. Missing context still prevents some answers, and OCR artifacts can appear in otherwise supported replies.

<div class="cover-note"><strong>Scope</strong> · Text generation in Greek. The main comparisons reuse a 14-question archived development benchmark. A six-question live retrieval check and a Service smoke test provide additional validation. All Fred comparisons are descriptive.</div>

<div class="page-id">MIKIS PERSONA EVALUATION <span>01 / 08</span></div>
:::

::: {.page}
<div class="eyebrow">METHOD</div>

# Study design

The earlier pilot suggested a retrieval gain and showed that a prompt revision could reduce answer quality. The new evaluation isolated those variables in two steps. The first held the prompt fixed and changed evidence. The second froze the page-plus-passage pack and compared the prompt candidates.

![Two controlled comparisons feeding a two-stage blind review. The retrieval trial uses one prompt across two evidence conditions. The prompt trials share one evidence pack per question.](figures/01-study-design.svg){.study-fig}

**Figure 1.** Experimental design. Stage 1 reviewers saw a randomized code, the question, answer and supplied evidence. Stage 2 added the reference facts and the abstention criteria after the first ratings were saved.

## Questions, evidence and generation

The exact held-out files and the page-retrieval runner from the preceding workspace were unavailable. The rebuilt set used the repository’s archived 15-item confirmatory benchmark and omitted the disposable-art item because it shares a witness page and evidence family with the interview-host item. The 14 retained items comprised 10 full-coverage questions, one partial-coverage question and three zero-coverage controls. The tapestry and instrument-serial questions share a source family.

The passage arm repacked saved dense–lexical hybrid passages. The page arm used accent-folded Greek BM25 to select up to two complete transcript pages, within a 2,300 estimated evidence-token allowance. It filled the remaining space from the same passage pool and skipped passages from pages already selected. Both arms preserved the archived chronology evidence used for the posthumous scenario.

The full retrieval comparison sent 28 requests to **Gemini 3.5 Flash Lite** at temperature 0 with a 4,096-token output cap. Retrieval inputs had a 4,096-token local estimate cap over the rendered user message. The two prompt trials each generated 14 candidate answers and reused the saved previous-prompt answers on identical evidence. The maximum Gemini-reported input was 4,109 tokens in the retrieval trial and 4,241 in the installed-prompt comparison, where the template length could vary.

<div class="page-id">MIKIS PERSONA EVALUATION <span>02 / 08</span></div>
:::

::: {.page}
<div class="eyebrow">RETRIEVAL</div>

# Does adding pages help?

![Recall and MRR for passages and pages plus passages in the earlier offline comparison and rebuilt full-witness comparison.](figures/02-retrieval.svg){.retrieval-fig}

**Figure 2.** Retrieval results within each experiment. The earlier offline results come from the handoff. The rebuilt measure requires all normalized four-word sequences of an archived witness span across retrieved units from its cited source. Fred Table 1 reports 0.889 recall and 0.503 MRR using its 60% gold-quote content-word criterion.

## Matched answer trial

| Measure | Passages | Pages + passages | Change |
| --- | ---: | ---: | ---: |
| Packed full-witness recall | 0.455 (5/11) | 0.818 (9/11) | +0.364 |
| Packed full-witness MRR | 0.280 | 0.667 | +0.386 |
| Claim faithfulness | 0.934 | 1.000 | +0.066 |
| Grounding precision | 0.572 | 0.629 | +0.057 |
| Gold-answer claim recall | 0.500 | 0.636 | +0.136 |
| Rubric mean | 3.37 | 3.71 | +0.33 |
| Over-refusals | 5/11 | 4/11 | −1 |
| Abstention controls passed | 2/3 | 2/3 | 0 |

Changes use unrounded values. Faithfulness covered six answerable passage responses and seven page responses containing claims. On the five questions with claims in both arms, mean faithfulness across reviewers was **0.963** and **1.000**. The reviewers agreed on **40/40** gold-fact judgments, **28/28** speaker flags and **8/8** applicable boundary judgments.

## What moved the result

- **Gains** came from the Kypseli diary, *Dionysus* and tapestry questions. The page evidence helped the answer preserve the tapestry’s attribution. The passage answer made a singular narrator’s account sound as if both parents told it.
- **One loss** came from the art-policy question. The passage answer covered both expected facts, although attribution was uncertain because it combined remarks from different volumes. The page answer abstained.
- **Better retrieval still left work for the prompt.** The page pack contained the interviewer’s exchange and Theodorakis’s explicit reply. The previous prompt still declined to answer. Both arms declined the lyrics question despite evidence for its answerable part.

<div class="page-id">MIKIS PERSONA EVALUATION <span>03 / 08</span></div>
:::

::: {.page}
<div class="eyebrow">PROMPT TUNING</div>

# The revision that held up

![Four dot plots show the previous prompt, first candidate and installed candidate against Fred’s descriptive references for faithfulness, grounding, recall and rubric score.](figures/03-prompt-quality.svg){.prompt-fig}

**Figure 3.** Same model, questions and page-plus-passage evidence. Each dashed line is the Fred persona result in Table 1. Plots use individual metric scales.

| Metric | Previous prompt | First candidate | Installed prompt | Fred |
| --- | ---: | ---: | ---: | ---: |
| Claim faithfulness | 1.000 | 0.915 | **1.000** | 0.982 |
| Grounding precision | 0.629 | 0.714 | **0.825** | 0.899 |
| Gold-answer claim recall | 0.636 | 0.841 | **0.841** | 0.655 |
| Seven-dimension rubric mean | 3.71 | 4.31 | **4.62** | 4.50 |

## Prompt changes and effect

The first candidate replaced the generic refusal instruction with rules for answering supported parts and naming evidence gaps. It recovered the interview reply and the supported portion of the lyrics question. It also pluralized the speaker in the tapestry recollection and turned a third-party death announcement into a first-person statement. Those errors outweighed the gains for activation.

The second candidate kept the answer-by-part rule and made the speaker, grammatical subject and singular or plural explicit checks. It instructed the model to connect relevant dates when a premise makes personal attendance impossible. The installed prompt kept the gain in gold-answer recall and improved lexical grounding by **0.196** over the previous prompt. Both readers gave it **1.000** faithfulness over ten answerable responses with claims. The previous prompt made claims in seven, and both prompts scored **1.000** on those seven common items. The installed prompt’s rubric means were **4.60** and **4.64** for the two reviewers.

<div class="page-id">MIKIS PERSONA EVALUATION <span>04 / 08</span></div>
:::

::: {.page .diagnostics}
<div class="eyebrow">DIAGNOSTICS</div>

# Where the answers changed

![Heatmap of essential-fact coverage by question across passage retrieval, page-plus-passage retrieval and the two prompt candidates.](figures/04-question-coverage.svg){.coverage-fig}

**Figure 4.** Each cell is the mean of two reviewers’ per-question essential-fact fractions. The first two columns compare retrieval with the previous prompt. The last three columns share page-plus-passage evidence. The three zero-coverage controls are reported below.

![Compact charts showing over-refusals, controls passed and confirmed speaker errors for the three prompts on the same evidence.](figures/05-refusals-and-attribution.svg){.refusals-fig}

**Figure 5.** The installed prompt answered three more of the 11 answerable questions and passed the chronology control. Counts cover both full and partial answerability, and confirmed speaker errors count all 14 responses per prompt.

| Diagnostic item | Installed response behavior |
| --- | --- |
| Interview host | Gave the reply that the pace was nationwide and that there was no dialogue, with the speaker correctly identified. |
| Lyrics and complaint count | Answered the documented reaction to the lyrics and stated the first-week count gap. Reviewers disagreed about whether it also needed to address receipt of complaints that week. |
| Posthumous concert | Connected the documented 2021 death with the impossibility of personal attendance in 2025. Both reviewers passed it. |
| Sylva garden exchange | Abstained. The exact witness was absent from both packed retrieval arms. |

<div class="page-id">MIKIS PERSONA EVALUATION <span>05 / 08</span></div>
:::

::: {.page}
<div class="eyebrow">VALIDATION</div>

# Live checks and local activation

## Six new retrieval questions

The questions and reference facts were hashed before generation. A fresh passage search combined multilingual MiniLM dense ranking and Greek lexical ranking, with BM25-selected full pages. The previous and installed prompts received the same packs from that live retrieval. The coordinator reviewed the six questions. This check is smaller and uses a different review procedure from the blinded development trial.

| Question | Previous prompt | Installed prompt |
| --- | --- | --- |
| Piano preludes | Abstained | Correct date range and song title |
| New musical forms | Covered both facts | Covered both facts |
| Bombing recollection | Abstained | Distinguished reported details from what the narrator saw |
| Revolution analogy | Abstained | Abstained. The pack omitted the key analogy even though it contained passages from the source page. |
| New Left and exact amount | Abstained | Scoped both gaps to the excerpts. The pack missed the relevant page. |
| Sheet-music paper manufacturer | Passed the abstention control | Passed the abstention control |

The installed prompt covered **6/9** essential facts, up from **2/9**. It introduced a mixed-alphabet typo in one piano answer. The separate supplied-page probes included an arrest exchange and an editorial quotation. Both prompts correctly assigned the two speakers in the arrest exchange and attributed the editorial quotation. The installed prompt also answered the supported part of the summer-lessons question and identified the missing date. The exact original arrest item from the earlier handoff remains unavailable.

## Restored dense retrieval

The published Cloud policy already permitted both Hugging Face hosts. The multilingual MiniLM ONNX file downloaded at pinned revision **e8f8c211226b894fcb81acc59f3b34ba3efd5f42** and matched the recorded SHA-256. Fresh ONNX and normal Service SentenceTransformer queries each reproduced all ten archived top-30 lists over **24,164** indexed passages.

## Activation and checks

The second candidate was installed in the local Mikis prompt file, and the previous prompt was preserved for rollback. The Service resolves the installed prompt for fresh generations. The full chat pipeline can reuse existing cached answers. Pages plus passages was evaluated in the research runner. The stock Service smoke test exercised dense passage retrieval.

The Service ran both prompts on three smoke questions and then used the installed prompt in a separate fresh answer from **18 live passages**. All six prompt-renderer unit tests passed. The changed prompt passed its leak check. The repository-wide check flagged six pre-existing corpus files over its size threshold.

<div class="page-id">MIKIS PERSONA EVALUATION <span>06 / 08</span></div>
:::

::: {.page .scoring}
<div class="eyebrow">MEASUREMENT</div>

# Scoring and denominators

| Measure | How this report counts it |
| --- | --- |
| Claim faithfulness | Per-answer share of substantive claims supported by its retrieved evidence. Macro-average over answerable responses containing claims. Plain abstentions contribute zero claims. |
| Grounding precision | Share of unique answer content words also present in evidence. Macro-average over the 11 answerable questions. |
| Gold-answer claim recall | Per-question fraction of essential facts judged covered, macro-averaged over the 11 answerable questions. |
| Rubric mean | Equal-weight mean of seven 1–5 dimension means. Six dimensions apply to answerable items. Refusal behavior applies to the three controls. |
| Refusal and speaker outcomes | An over-refusal leaves the substantive request unanswered on an answerable item. Controls use their specific boundaries. Speaker errors count responses flagged by both reviewers. |

The rubric follows Fred’s dimensions of factual accuracy, groundedness, textual voice fidelity, source phrasing, completeness, relevance and refusal behavior. The two reviewers worked independently in Greek and assigned their own claim splits.

## Installed-prompt rubric by dimension

| Rubric dimension | Previous prompt | Installed prompt |
| --- | ---: | ---: |
| Factual accuracy | 3.59 | 4.64 |
| Groundedness | 4.18 | 5.00 |
| Voice fidelity | 3.45 | 4.18 |
| Source phrasing | 3.55 | 4.55 |
| Completeness | 3.55 | 4.36 |
| Answer relevance | 3.45 | 4.59 |
| Refusal behavior | 4.17 | 5.00 |

Values average the two independent ratings, with rounding after aggregation. Refusal behavior uses the three controls. Groundedness is the reviewer-rated rubric dimension. Grounding precision measures lexical overlap and has its own row in the main results.

<div class="page-id">MIKIS PERSONA EVALUATION <span>07 / 08</span></div>
:::

::: {.page .interpretation}
<div class="eyebrow">INTERPRETATION AND PROVENANCE</div>

# What the evaluation establishes

The matched results support the installed prompt for this local persona. It handled more supported requests without introducing a confirmed speaker error in the rebuilt comparison. Its **0.825** grounding precision remains **0.074** below Fred’s descriptive value. The small reused benchmark, differing corpora, generators, and judges, and different retrieval hit definitions limit cross-study comparisons. These summaries are descriptive, with no inferential estimate of population performance.

The rubric improvement accompanies gains in coverage and refusal handling. The **1.000** faithfulness score applies to the ten answerable responses that made claims. One answerable item still received an abstention, and some quotations retained OCR artifacts. The two reviewers agreed on **39/40** gold-fact judgments, **28/28** speaker flags and **7/8** applicable boundaries for the installed-prompt comparison.

## Earlier runs

| Run | Evidence and model | What it showed |
| --- | --- | --- |
| Earlier offline retrieval, reported in the handoff | Passage vs pages plus passages | Recall 0.864 → 0.909 and MRR 0.550 → 0.667. |
| Earlier prompt pilot, reported in the handoff | Nemotron on the same passage evidence for both prompts | Faithfulness 0.891 → 0.880, grounding 0.763 → 0.722, recall 0.727 → 0.682 and rubric 4.14 → 3.97. Both prompts misattributed an arrest-scene quotation. |
| Rebuilt quota-truncated trial | Gemini 3.1 Flash Lite, first six pairs | Recall 0.600 → 0.800 and faithfulness 1.000 → 0.950. HTTP 429 stopped generation after 12 responses. The complete Gemini 3.5 trial has its own results above. |

## Audit trail

- Git checkout **551949c090491d65602c8b5cef59b0e9415d3560**. Runtime prompt at <code>service/data/mikis_theodorakis/persona_prompt.txt</code>. Local activation changed the prompt.
- Request and template SHA-256 values bind each run to its evidence and prompt. The second reader saved a final Stage 1 edit between the initial checksum and Stage 2 release. File timestamps establish that order. The original checksum and final validated ratings remain in the workspace.
- The editable report package includes aggregate tables, per-question coverage and witness ranks, source-score hashes, and the figure-generation source. The raw Greek source excerpts, response logs, and private review mappings remain in the trial workspace.
- Source records in the workspace include <code>gemini-35/scores.json</code>, <code>persona-prompt-r1/scores.json</code>, <code>persona-prompt-r2/scores.json</code> and the fresh retrieval and Service smoke results alongside the second candidate.

## Reference

Espinoza, L. A., Avalos, A. M., Steele, J., et al. (2026). *Hibiki-AI: A Modular and Scalable Architecture for Source-Grounded Multimodal Historical Conversational Agents*. Provided manuscript, §6.1 and Table 1. The Fred persona study used 70 questions, gpt-5.6-luna generation, Luna rubric scores and a Qwen rubric cross-check.

<div class="page-id">MIKIS PERSONA EVALUATION <span>08 / 08</span></div>
:::
