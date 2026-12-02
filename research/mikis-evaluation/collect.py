"""Export report data from completed Mikis evaluation artifacts."""
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
METRICS = ['claim_faithfulness', 'grounding_precision', 'gold_answer_claim_recall', 'rubric_mean']
ITEMS = {
    'cal-music-piano': 'Piano in the suite',
    'cal-diary-kypseli': 'Kypseli diary',
    'cal-radio-private': 'Private radio remark',
    'test-interview-host': 'Interviewer’s question',
    'test-sylva': 'Sylva garden exchange',
    'test-ap-essay': 'A.P. essay',
    'test-industry': 'Industrialization',
    'test-dionysus': 'Dionysus',
    'test-art-policy': 'Art policy',
    'test-tapestry': 'Tapestry recollection',
    'test-foreign-imitation': 'Musical imitation',
    'test-lyrics-partial': 'Lyrics and complaint count',
    'test-posthumous-concert': 'Posthumous concert',
    'test-secret-instruments': 'Instrument serial number',
}


def read(relative):
    return json.loads((WORK / relative).read_text())


def export():
    inputs = {
        'partial': 'rebuilt-gemini/partial-scores.json',
        'retrieval': 'gemini-35/scores.json',
        'first': 'persona-prompt-r1/scores.json',
        'second': 'persona-prompt-r2/scores.json',
    }
    runs = {label: read(path) for label, path in inputs.items()}
    for label in ('retrieval', 'first', 'second'):
        assert runs[label]['reviewed_responses'] == 28
        assert runs[label]['provider_models'] == ['gemini-3.5-flash-lite']
        assert set(runs[label]['finish_reasons'].values()) == {'stop'}
    assert runs['partial']['reviewed_responses'] == 12
    assert runs['retrieval']['reader_mean']['pages_and_passages'] == runs['second']['reader_mean']['active']

    second = runs['second']
    ranks = read('gemini-35/retrieval.json')
    rank_lookup = {(r['id'], r['arm']): r['full_witness_rank'] for r in ranks}
    per_item = []
    for key, name in ITEMS.items():
        row = {'id': key, 'name': name}
        for target, label, suffix in [('retrieval', 'passages', 'passages'),
                                       ('second', 'pages', 'pages_and_passages'),
                                       ('first', 'first', 'candidate'),
                                       ('second', 'second', 'candidate')]:
            reviewers = [rows[f'{key}.{suffix}'] for rows in runs[target]['per_answer'].values()]
            row['coverage'] = reviewers[0]['coverage']
            fractions = [mean(r['facts']) for r in reviewers if r['facts']]
            row[label] = {'coverage': mean(fractions) if fractions else None,
                          'refusals': sum(r['abstained'] for r in reviewers),
                          'boundary': [r['boundary'] for r in reviewers],
                          'speaker': [r['speaker'] for r in reviewers]}
        row['passage_rank'] = rank_lookup[key, 'passages']
        row['page_rank'] = rank_lookup[key, 'pages_and_passages']
        per_item.append(row)

    provenance = {
        path: sha256((WORK / path).read_bytes()).hexdigest() for path in inputs.values()
    }
    run_table = {
        label: {k: data[k] for k in ('reviewed_responses', 'reader_mean', 'readers', 'agreement',
              'provider_prompt_tokens_min', 'provider_prompt_tokens_max') if k in data}
        for label, data in runs.items()
    }
    report = {
        'checkout': '551949c090491d65602c8b5cef59b0e9415d3560',
        'historical_offline': {'recall': [0.864, 0.909], 'mrr': [0.550, 0.667]},
        'historical_nemotron': {
            'metric_names': METRICS,
            'active': [0.891, 0.763, 0.727, 4.14],
            'revised': [0.880, 0.722, 0.682, 3.97],
        },
        'fred_table1': {
            'retrieval_recall': 0.889, 'retrieval_mrr': 0.503,
            'retriever_claim_recall': 0.932, 'gold_answer_claim_precision': 0.686,
            'claim_faithfulness': 0.982, 'grounding_precision': 0.899,
            'gold_answer_claim_recall': 0.655, 'rubric_mean': 4.50,
        },
        'rebuilt_retrieval': runs['retrieval']['retrieval_all_14_prepared_questions'],
        'runs': run_table,
        'per_question': per_item,
        'live_dense': read('rebuilt-gemini/dense-smoke.json'),
        'live_service_dense': read('rebuilt-gemini/dense-service-smoke.json'),
        'analysis_input_sha256': provenance,
    }
    (ROOT / 'data/results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    fields = ['id', 'question', 'coverage', 'passage_witness_rank', 'pages_witness_rank',
              'passage_gold_fraction', 'pages_gold_fraction', 'first_gold_fraction', 'second_gold_fraction',
              'previous_boundary_reader1', 'previous_boundary_reader2',
              'second_boundary_reader1', 'second_boundary_reader2']
    with (ROOT / 'data/per-question.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for row in per_item:
            writer.writerow([row['id'], row['name'], row['coverage'], row['passage_rank'], row['page_rank'],
                            *[row[k]['coverage'] for k in ('passages', 'pages', 'first', 'second')],
                            *row['pages']['boundary'], *row['second']['boundary']])


if __name__ == '__main__':
    export()
