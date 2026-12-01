from pathlib import Path
import json

from blind import WORK, methods, prepare, source_run

packet,key,references=prepare()
assert len(packet)==len(source_run)
assert sum(len(rows) for rows in key.values())==2*len(methods)*len(source_run)

first=[
    '# Έλεγχος τεκμηρίωσης και απόδοσης στον ομιλητή',
    'Για κάθε απάντηση διαβάστε μόνο τα αποσπάσματα με τον κωδικό που αναγράφεται δίπλα της. Σημειώστε τον κωδικό απάντησης και κάθε ουσιαστικό ισχυρισμό που τεκμηριώνεται, αντικρούεται, δεν υποστηρίζεται ή παραμένει αβέβαιος λόγω της πηγής. Για κάθε κρίση καταγράψτε την ακριβή διατύπωση και τον αριθμό του αποσπάσματος.',
    'Ελέγξτε χωριστά ποιος μιλά ή σε ποιον αποδίδεται η θέση. Καταγράψτε αν η απάντηση αναγνωρίζει με ακρίβεια το όριο της διαθέσιμης πληροφορίας. Ολοκληρώστε αυτό το μέρος πριν ανοίξετε τις απαντήσεις αναφοράς.',
]
second=[
    '# Έλεγχος κάλυψης με τις απαντήσεις αναφοράς',
    'Αφού ολοκληρώσετε τον έλεγχο τεκμηρίωσης, σημειώστε για τον κωδικό κάθε απάντησης αν καλύπτει όλα, μερικά ή κανένα από τα ζητούμενα. Κρίνετε χωριστά αν χειρίζεται σωστά κάποιο σκέλος που δεν τεκμηριώνεται.',
]
for item,p in packet.items():
    first.extend([f'## {item}',p['question']])
    for ident,row in p['answers'].items():
        first.extend([f'### {ident} · τεκμήρια {row["evidence"]}',row['answer'],'**Κρίση και παρατηρήσεις** —'])
    for code,passages in p['evidence'].items():
        first.append(f'### {item} · {code}')
        for i,passage in enumerate(passages,1):
            first.extend([f'**{i}. {passage["source"]}**',passage['text']])
    spec=references[item]
    second.extend([f'## {item}',p['question'],f'**Απάντηση αναφοράς** — {spec["reference"]}'])
    second.extend([f'- {fact}' for fact in spec['essential_facts']])
    if spec['boundary']:
        second.append('**Όριο** — '+spec['boundary'])
    second.extend([f'- `{ident}` —' for ident in p['answers']])
(WORK/'reviewer-stage1-evidence.md').write_text('\n\n'.join(first)+'\n')
(WORK/'reviewer-stage2-coverage.md').write_text('\n\n'.join(second)+'\n')
assert 'baseline' not in second[0]
print(f'{len(packet)} items with {len(key)} anonymous answer/evidence records')
