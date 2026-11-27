"""Read-only audit of saved v99 predictions; no models, training, or source edits.

Print original auto/oracle counts and exact one-to-one correct-count ceiling.
The one-to-one diagnostic only optimizes correct counts, not error categories.
"""
import collections
import inspect
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(r'D:\Assign\JIUJITSU')
sys.path.insert(0, str(ROOT / 'tools/two_athlete'))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9

BASE = ROOT / 'data/derived/two_athlete/eval_v98_merged/v99_38g'
anns = e8.load_slot(BASE / 'annotations', 1)
source = inspect.getsource(ev.score_frame)
marker = "    for aid in ('A', 'B'):\n"
assert source.count(marker) == 1
prefix = source.split(marker)[0]
replacement = '''    diagnostics = {}
    for aid in ('A', 'B'):
        opts = ([None] + list(range(len(preds)))) if usable[aid] is not None and not transition else [None]
        diagnostics[aid] = [(o, sum(r['outcome'] == 'correct' for r in classify(o, aid))) for o in opts]
    independent = {a: max(diagnostics[a], key=lambda v: (v[1], v[0] is not None)) for a in ('A', 'B')}
    pairs = [(a, b) for a, b in itertools.product(diagnostics['A'], diagnostics['B'])
             if a[0] is None or b[0] is None or a[0] != b[0]]
    best_pair = max(pairs, key=lambda p: p[0][1] + p[1][1])
    return dict(independent_correct=sum(v[1] for v in independent.values()),
                one_to_one_correct=sum(v[1] for v in best_pair),
                reuse=independent['A'][0] is not None and independent['A'][0] == independent['B'][0])
'''
namespace = dict(ev.__dict__)
namespace['itertools'] = itertools
exec(prefix.replace('def score_frame(', 'def audit_frame(') + replacement, namespace)
audit_frame = namespace['audit_frame']
counts = collections.Counter()
examples = []
with e9.with_hips():
    # The dynamically compiled function uses the same joint types as v79.
    namespace['JOINT_TYPES'] = ev.JOINT_TYPES
    for group, ann in sorted(anns.items()):
        pred = e9.add_hips(json.loads((BASE / 'inference/rtmo_rtmw' / (group + '.json')).read_text(encoding='utf-8')))
        frame_preds = {f['source_frame_index']: f['people'] for f in pred['frames']}
        for frame in ann['frames']:
            if frame['review_status'] != 'complete':
                continue
            people = frame_preds[frame['source_frame_index']]
            for mode in ('auto', 'oracle_assignment'):
                rows = ev.score_frame(frame, people, 0.05, mode)
                for row in rows:
                    counts[mode + '_' + row['outcome']] += 1
            result = audit_frame(frame, people, 0.05)
            counts['frames'] += 1
            counts['independent_correct_check'] += result['independent_correct']
            counts['one_to_one_correct'] += result['one_to_one_correct']
            counts['reuse_frames'] += result['reuse']
            if result['independent_correct'] != result['one_to_one_correct']:
                examples.append(dict(group=group, frame=frame['source_frame_index'], **result))

saved = json.loads((BASE / 'results/results.json').read_text(encoding='utf-8'))['models']['rtmo_rtmw']
for mode in ('auto', 'oracle_assignment'):
    for outcome, number in saved[mode + '@0.05']['outcomes'].items():
        assert counts[mode + '_' + outcome] == number, (mode, outcome)
assert counts['independent_correct_check'] == counts['oracle_assignment_correct']
print(json.dumps(dict(source=str(BASE), known_results_reproduced=True,
                      counts=counts, frames_with_correct_ceiling_gap=examples,
                      note='Exploratory diagnostic of already-used development data. One-to-one correct ceiling only; no new opponent-swap rate.'),
                 ensure_ascii=False, indent=2))
