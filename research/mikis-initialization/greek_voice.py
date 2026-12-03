"""Greek-language development adaptation of Hibiki's textual voice metrics.

The inventory is selected using the tagged UD Greek GDT r2.16 training corpus
before measuring any Mikis data. Numerics follow service/eval/system_eval.py
and service/eval/idiolect_profile.py, including the final partial window.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from math import hypot
from pathlib import Path
import re
from statistics import mean, pstdev
import unicodedata

GDT_URL = 'https://raw.githubusercontent.com/UniversalDependencies/UD_Greek-GDT/r2.16/el_gdt-ud-train.conllu'
GDT_SHA256 = '15a347b75da000ae9136f6d846a99271ef9b9f1bf7108f7ef84d76cf3642685a'
BUILD_SHA256 = '47585f870043473bc73bb309f31fdb418576f2e99a17f01336e2c179cfed0294'
TAGS = {'ADP', 'AUX', 'CCONJ', 'DET', 'PART', 'PRON', 'SCONJ'}
# Keep ό,τι distinct from ότι. Punctuation (including elision) marks a boundary.
WORD = re.compile(r'(?<!\w)ό,τι(?!\w)|[^\W_]+')
SIZE = 68  # Number of forms in Hibiki's English function-word inventory.


def tokens(text):
    text = unicodedata.normalize('NFC', text.lower())
    return WORD.findall(text.replace('[γέλια]', ' '))


def greek_form(word):
    return word.isalpha() and all('GREEK' in unicodedata.name(ch, '') for ch in word)


def greek_inventory(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != GDT_SHA256:
        raise ValueError('Expected the r2.16 Greek GDT training file.')
    counts, grammatical = Counter(), Counter()
    for sentence in path.read_text().strip().split('\n\n'):
        rows = [line.split('\t') for line in sentence.splitlines() if not line.startswith('#')]
        tags = {int(r[0]): r[3] for r in rows if r[0].isdigit()}
        consumed = set()
        for row in rows:
            idx, surface = row[:2]
            if '-' in idx:
                first, last = map(int, idx.split('-'))
                parts = range(first, last + 1)
                is_function = all(tags[i] in TAGS for i in parts)
                consumed.update(parts)
            elif idx.isdigit() and int(idx) not in consumed:
                is_function = tags[int(idx)] in TAGS
            else:
                continue
            forms = tokens(surface)
            if len(forms) != 1 or not (greek_form(forms[0]) or forms[0] == 'ό,τι'):
                continue
            counts[forms[0]] += 1
            if is_function:
                grammatical[forms[0]] += 1
    # Resolve homographs by majority POS. At scoring time we count surface forms.
    candidates = [w for w in grammatical if grammatical[w] * 2 > counts[w]]
    selected = sorted(candidates, key=lambda w: (-grammatical[w], w))[:SIZE]
    return {w: {'grammatical_uses': grammatical[w], 'surface_uses': counts[w]} for w in selected}


def vector(words, forms):
    if not words:
        raise ValueError('A frequency vector requires at least one token.')
    counts = Counter(words)
    return [counts[w] / len(words) for w in forms]


def score(reference, answers):
    """Score answer vectors in one joint pool, using the paper's two distances."""
    if len(reference) < 2 or not answers:
        raise ValueError('Need at least two reference windows and one answer.')
    dim = len(reference[0])
    if not dim or any(len(v) != dim for v in reference + answers):
        raise ValueError('All vectors must use one nonempty inventory.')
    ref_columns = list(zip(*reference))
    all_columns = list(zip(*(reference + answers)))
    ref_mu = [mean(c) for c in ref_columns]
    pool_mu = [mean(c) for c in all_columns]
    ref_sd = [pstdev(c) or 1e-9 for c in ref_columns]
    pool_sd = [pstdev(c) or 1e-9 for c in all_columns]
    centroid = [(r - p) / s for r, p, s in zip(ref_mu, pool_mu, pool_sd)]
    result = []
    for v in answers:
        z = [(x - m) / s for x, m, s in zip(v, pool_mu, pool_sd)]
        norm = hypot(*centroid) * hypot(*z)
        cosine = 1 - sum(x*y for x, y in zip(centroid, z)) / norm if norm else None
        burrows = mean(abs(x-m) / s for x, m, s in zip(v, ref_mu, ref_sd))
        result.append({'cosine_delta': cosine, 'burrows_delta': burrows})
    return result


def candidate_observations(records):
    # Exploratory proposals from the build transcript, awaiting comparison with the bare LLM.
    proposed = [('Flow', 'δηλαδή'), ('Flow', 'λοιπόν'), ('Flow', 'να σας πω'),
                ('Certainty', 'δεν ξέρω'), ('Wording', 'και λοιπά')]
    observations = []
    for category, phrase in proposed:
        target = tokens(phrase)
        witnesses = []
        for record in records:
            words = tokens(record['text'])
            count = sum(words[i:i+len(target)] == target for i in range(len(words)))
            if count:
                witnesses.append({'time': record['timestamp'], 'count': count})
        observations.append({
            'candidate_category': category, 'candidate': phrase,
            'occurrences': sum(row['count'] for row in witnesses),
            'distinct_build_turns': len(witnesses), 'witnesses': witnesses,
        })
    return {
        'status': 'Exploratory observations on build turns only. Keyness versus default-model answers remains untested.',
        'observations': observations,
    }


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def run(build, gdt, out):
    if hashlib.sha256(build.read_bytes()).hexdigest() != BUILD_SHA256:
        raise ValueError('Expected the 44-turn build split from the supplied interview.')
    records = [json.loads(line) for line in build.read_text().splitlines()]
    inventory = greek_inventory(gdt)
    stream = []
    flags = []
    for r in records:
        words = tokens(r['text'])
        stream.extend(words)
        for word in words:
            names = [unicodedata.name(ch, '') for ch in word]
            if any('GREEK' in n for n in names) and any('LATIN' in n for n in names):
                flags.append((r['timestamp'], r['pdf_page'], 'mixed Greek/Latin token', word))
        for mark in re.findall(r'\[[^\]]+\]', r['text']):
            flags.append((r['timestamp'], r['pdf_page'], 'stage direction', mark))
    windows = [stream[i:i+300] for i in range(0, len(stream), 300)]
    vectors = [vector(w, inventory) for w in windows]
    counts = Counter(stream)
    ref_zero = [w for w, col in zip(inventory, zip(*vectors)) if pstdev(col) == 0]
    # Each fold has multiple pseudo-answers in the common standardization pool.
    # These are genuine-speaker transcript windows, never evaluation answers.
    checks = {}
    for i, name in enumerate(('odd_windows_as_reference', 'even_windows_as_reference')):
        reference = vectors[i::2]
        probes = vectors[1-i::2]
        constant = [w for w, col in zip(inventory, zip(*reference)) if pstdev(col) == 0]
        checks[name] = {
            'constant_reference_forms': constant,
            'window_probes': score(reference, probes),
        }
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/'candidate-observations.json', candidate_observations(records))
    write_json(out/'inventory.json', {
        'training_source': GDT_URL, 'training_sha256': GDT_SHA256,
        'credit': 'UD Greek GDT contributors, ILSP/Athena RC, CC BY-NC-SA 3.0',
        'parts_of_speech': sorted(TAGS), 'forms': inventory})
    write_json(out/'build-diagnostic.json', {
        'stage':'build-only technical diagnostic', 'input_sha256': BUILD_SHA256,
        'turns':len(records), 'tokens':len(stream), 'inventory_size':len(inventory),
        'hits':sum(counts[w] for w in inventory), 'observed_forms':sum(counts[w]>0 for w in inventory),
        'window_sizes':[len(w) for w in windows], 'constant_features':ref_zero,
        'turns_with_flags':len({row[0] for row in flags}), 'checks': checks})
    with (out/'transcription-flags.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['timestamp','PDF page','reason','observed form (normalized for mixed-script tokens)'])
        writer.writerows(flags)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('gdt', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.build, args.gdt, args.out)
