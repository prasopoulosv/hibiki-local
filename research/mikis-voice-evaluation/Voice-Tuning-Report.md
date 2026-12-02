---
title: "Improving CPU speech and measuring resemblance to Mikis"
subtitle: "Speech evaluation supplement to the Hibiki Mikis Theodorakis working paper"
lang: en
---

CPU-only synthesis ran successfully. Across six Greek replies, automatic take
selection reduced pooled word error from **38.4%**
to **26.4%**. The baseline and improved variants
all took longer to generate than to play. Two speaker encoders measured the
outputs alongside genuine recorded excerpts from Theodorakis.

## Matched speech improvements

Hibiki's OmniVoice 0.2.1 worker ran with PyTorch 2.8.0 CPU on an Intel Xeon
Platinum 8573C host with a four-core quota. The earlier isolated eight-step
benchmark took a median **80.5 s** per reply and ran at **4.84× real time**.
The six baseline responses had **38.4%** pooled word error under the
independently run Whisper-small audit. Pilot
variants reused the exact original answers for scoring. Text preparation used
monotonic Greek, verbalized the tested numbers, and split long passages. The
audited WER combines synthesis and ASR errors.

| Variant | Matched replies | Baseline WER | Variant WER | Median RTF |
| --- | ---: | ---: | ---: | ---: |
| Bfloat16, 16 steps | 1 | 35.7% | 7.1% | 19.62× |
| Int8 LLM, 16 steps | 3 | 27.9% | 76.5% | 5.74× |
| Float32, 16 steps | 3 | 43.9% | 23.6% | 14.22× |
| ERT reference, 12 steps | 2 | 23.7% | 10.5% | 15.72× |
| Automatically selected takes | 6 | 38.4% | 26.4% | 10.48× |

The float32 candidate improved all three matched replies. For the long essay,
word edits fell from 49 to 24 out of
88 words. The ERT-conditioned candidate had the lowest
pooled WER among variants tested on more than one reply. Its two clips were
more than twice as long in playback as the matching baseline clips. The int8
LLM trial substantially increased word errors on its three tested replies.

RTF is compute seconds per playback second. Timing here is descriptive.
Some follow-up runs shared CPU time, and the archive-conditioned variant used
two threads. For take selection, the displayed cost adds the time of eligible
synthesis attempts and excludes validation time. The selection used a separate
Whisper-base checkpoint, a conditioning-clip voice guard and a deterministic
tie break. Whisper-small and the held-out recordings were used to evaluate the
result. The selector chose 3 from Float32, 16 steps, 3 from the eight-step baseline. Scores are development results on
the previously used texts.

## Comparison with recorded Mikis speech

We used a nonoverlapping tail from Hibiki's reference WAV, the speech track
of its talking video, and two on-camera speech excerpts from ERT's
*Monogram*. The latter excerpts are from the same programme session. ERT names
Theodorakis in the on-screen caption. The listening video has a silent audio
track. A clip from the Manos Eleftheriou interview serves as the different-speaker
control. The archive-conditioned variant uses one Monogram excerpt as input.
The other Monogram excerpt is disjoint from it, and the repository talking
clip comes from a distinct source.

| Speaker encoder | Recorded Mikis, different sessions | Recorded Mikis vs control |
| --- | ---: | ---: |
| WeSpeaker | 0.444 to 0.687 | -0.033 to 0.067 |
| WavLM | 0.937 to 0.971 | 0.783 to 0.832 |

Each value below compares the same generated replies under the baseline and
variant. The scores are cosine similarities between speaker embeddings.
WeSpeaker and WavLM use different scales. The ranges above describe the observed
reference clips and carry no population-level decision threshold.

| Variant | Encoder | Repository talking clip | Held-out Monogram clip |
| --- | --- | ---: | ---: |
| Bfloat16, 16 steps | WeSpeaker | 0.576 → 0.516 | 0.368 → 0.381 |
| Bfloat16, 16 steps | WavLM | 0.926 → 0.952 | 0.924 → 0.943 |
| Int8 LLM, 16 steps | WeSpeaker | 0.576 → 0.364 | 0.393 → 0.229 |
| Int8 LLM, 16 steps | WavLM | 0.919 → 0.863 | 0.928 → 0.856 |
| Float32, 16 steps | WeSpeaker | 0.576 → 0.593 | 0.382 → 0.432 |
| Float32, 16 steps | WavLM | 0.926 → 0.931 | 0.924 → 0.933 |
| ERT reference, 12 steps | WeSpeaker | 0.574 → 0.417 | 0.381 → 0.534 |
| ERT reference, 12 steps | WavLM | 0.922 → 0.910 | 0.929 → 0.937 |
| Automatically selected takes | WeSpeaker | 0.575 → 0.583 | 0.396 → 0.403 |
| Automatically selected takes | WavLM | 0.922 → 0.915 | 0.926 → 0.931 |

Both encoders use four-second windows from mono 16 kHz audio. Scores use median
window-pair cosine within each audio pair and the median across matched replies.
The 16-step float32 variant improved word error and median resemblance to both
recordings in both encoders on its three matched replies. Both encoders rated
the ERT-conditioned candidate closer to the disjoint excerpt from the same
interview and farther from the repository clip. The ERT and repository
conditioning arms also differed in step counts and segmentation.
The listening comparison uses separate level-adjusted copies. The automated
scores use the unmodified clips.

![Paired word error rates and WeSpeaker scores against the disjoint ERT excerpt.](voice-comparison.png){width=100%}

## Sources and limitations

- On-camera speech at approximately 05:23–05:31 and 10:32–10:40. [ERT Monogram, Mikis Theodorakis](https://archive.ert.gr/id_91901/)
- Different-speaker control at approximately 04:15.5–04:23. [ERT Synantiseis, Manos Eleftheriou](https://archive.ert.gr/id_ps048418/)
- The model revision, reference manifest, per-clip scores and exact synthesis options accompany this report.

The trials use a small reused development set and a single CPU host. The
archival recordings contain different speech from the generated answers.
The results measure acoustic resemblance and automatic transcript agreement.
Naturalness, listener-rated voice fidelity and generalization to fresh texts
require separate evidence. Recording era, channel and vocal register affect
both speaker encoders.
