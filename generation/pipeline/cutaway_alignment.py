"""Map an archival image's anchor phrase to the synthesized Greek narration."""

import math
import re
import unicodedata
from difflib import SequenceMatcher

TIMING_FILE = "photo-timing.json"
_WORDS = re.compile(r"[^\W_](?:[^\W_]|[\u0300-\u036f])*")
_OPTIONAL_FINAL_N = {"στην": "στη", "στον": "στο", "την": "τη", "τον": "το", "μην": "μη", "δεν": "δε"}
_SAME_VOWEL = {"ου": "ου", "αι": "ε", "ει": "ι", "οι": "ι", "υι": "ι", "η": "ι", "υ": "ι", "ω": "ο"}
_VOWELS = re.compile("|".join(_SAME_VOWEL))


def _normalize(word: str) -> str:
    normalized = "".join(c for c in unicodedata.normalize("NFD", word.casefold()) if not unicodedata.combining(c))
    normalized = _OPTIONAL_FINAL_N.get(normalized, normalized)
    return _VOWELS.sub(lambda match: _SAME_VOWEL[match.group()], normalized)


def align_photo(answer: str, photo: dict, chunks: list[dict]):
    """Use ASR word times only when the intended phrase and sentence boundary are supported."""
    words = list(_WORDS.finditer(answer))
    sentence = [index for index, word in enumerate(words)
                if photo["sentence_start"] <= word.start() < photo["sentence_end"]]
    anchor = [index for index in sentence
              if photo["anchor_start"] <= words[index].start() < photo["anchor_end"]]
    if not anchor:
        return None

    heard, times = [], []
    for chunk in chunks:
        start, end = chunk.get("timestamp") or (None, None)
        if (start is None or end is None or not 0 <= start < end < math.inf
                or (times and start < times[-1][0])):
            continue
        for word in _WORDS.finditer(chunk["text"]):
            heard.append(_normalize(word.group()))
            times.append((start, end))

    intended = [_normalize(word.group()) for word in words]
    matcher = SequenceMatcher(None, intended, heard, autojunk=False)
    if matcher.ratio() < 0.65:
        return None
    alignment = {i + shift: j + shift for i, j, count in matcher.get_matching_blocks()
                 for shift in range(count)}
    matched = [index for index in sentence if index in alignment]
    if not set(anchor).issubset(alignment) or len(matched) / len(sentence) < 0.8:
        return None
    if matched[0] - sentence[0] > 1 or sentence[-1] - matched[-1] > 1:
        return None
    # A missing phrase or a jump to another sentence can map an unrelated word with
    # the same spelling. Check the match is also plausible inside the timed interval.
    first, last = alignment[matched[0]], alignment[matched[-1]]
    if last - first + 1 > len(sentence) + max(2, len(sentence) // 5):
        return None
    anchor_heard = [alignment[index] for index in anchor]
    if anchor_heard != list(range(anchor_heard[0], anchor_heard[-1] + 1)):
        return None
    start = times[anchor_heard[0]][0]
    end = times[last][1]
    next_word = sentence[-1] + 1
    if next_word in alignment:
        end = min(end, times[alignment[next_word]][0])
    return (start, end) if end > start else None


def transcribe_photo(asr, audio_path, answer, photo):
    """Whisper produces word times. The known script determines which times to trust."""
    options = {"language": "el", "task": "transcribe"}
    result = asr(str(audio_path), return_timestamps="word", generate_kwargs=options)
    interval = align_photo(answer, photo, result["chunks"])
    if interval:
        return interval

    # A name may be hard to spell even when the rest of the narration is clear.
    intended = [_normalize(word) for word in _WORDS.findall(answer)]
    heard = [_normalize(word) for word in _WORDS.findall(result["text"])]
    if SequenceMatcher(None, intended, heard, autojunk=False).ratio() < 0.65:
        return None
    name = answer[photo["anchor_start"]:photo["anchor_end"]]
    prompt = asr.tokenizer.get_prompt_ids(name, return_tensors="pt")
    result = asr(str(audio_path), return_timestamps="word", generate_kwargs={**options, "prompt_ids": prompt})
    return align_photo(answer, photo, result["chunks"])
