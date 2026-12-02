# Greek CPU speech tuning and speaker comparison

The saved eight-step float32 trial is the baseline. Its six Greek texts are fixed. The same Whisper-small checkpoint and normalizer score each candidate against the original text, including when synthesis receives monotonic spelling, verbalized numerals, or shorter groups of words. Report errors on matched items before pooling. The earlier baseline's 38.4% pooled word error rate used all six items.

Candidate selection considers both word error and resemblance to held-out recordings. Speaker resemblance is evaluated by WeSpeaker ResNet34 and WavLM Base Plus SV. Both consume 16 kHz audio in four-second windows. Synthetic audio uses three evenly spaced windows. Reference audio uses two evenly spaced windows. The median of all window-pair cosines is the score for one audio pair. Model scales differ. The accompanying tables include genuine-to-genuine and different-speaker controls.

## Recorded comparisons

The first six seconds of Hibiki's local sample WAV condition the initial baseline and candidates. The remaining speech from that WAV shares the session and is disjoint from the conditioning interval. The local talking-video track contains a distinct spoken excerpt. Its repository provenance identifies it as the Mikis reference video. The listening video has a silent audio track and is omitted.

ERT's Monogram episode labels Mikis Theodorakis on camera and contains him speaking about his family. The evaluation uses two disjoint on-camera speech excerpts from that recording. They are held out from the initial candidates and are one recording session for generalization. The separate comparison clip from ERT's Manos Eleftheriou interview serves as a different-speaker control. Recordings were extracted locally from the publishers' public playback URLs. See references.json for program links and intervals.

An alternate conditioning run can use an ERT excerpt. In that case, the overlapping Monogram clip is excluded from external resemblance summaries. The disjoint Monogram excerpt remains a same-session comparison. Repository samples can then be separate-session comparisons.

## Interpretation

Speaker embeddings approximate acoustic likeness within this small set. Cosine is not a percent similarity or a speaker-identification threshold. Vocal age, recording channels, background audio, language, and the short excerpts affect the comparisons. WER includes model synthesis and recognition errors. Both automatic measures need listening review before a claim about naturalness or fidelity.
