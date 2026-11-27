"""v84 INTERIM evaluation: same as v83 but frames flagged 'shot_or_replay_transition = True' are treated as False IN MEMORY
(user decision 2026-10-08: "일단 다 없음"). Saved annotation files are NOT modified. Output: data/derived/two_athlete/eval_v84_interim."""
import copy
import json
from pathlib import Path

import eval_v78 as e8
import eval_v79 as e9
import eval_v82_conf as c8
from eval_v83_interim import ROOTS, D

OUT = D/'eval_v84_interim'
meta = {g: v for g, v in json.loads((D/'segment_selection_v76/group_meta_v82.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
saved = {g: r for g, r in e8.load_slot(Path('D:/Assign/JIUJITSU/data/annotations/eval_v79'), 1).items()
         if any(f['review_status'] == 'complete' for f in r['frames'])}
ann, overridden = {}, []
for g, r in saved.items():
    r = copy.deepcopy(r)
    for f in r['frames']:
        if f['review_status'] == 'complete' and f['shot_or_replay_transition'] is True:
            f['shot_or_replay_transition'] = False; overridden.append([g, f['source_frame_index']])
    ann[g] = r
res = None
for m, root in ROOTS.items():
    r = e9.run(ann, root, meta, [m], synthetic=False)
    if res is None: res = r
    else: res['models'].update(r['models']); res['knee_angle_2d'].update(r['knee_angle_2d'])
res['interim'] = dict(frames_by_group={g: sum(f['review_status'] == 'complete' for f in r['frames']) for g, r in ann.items()},
                      transition_overridden_in_memory=overridden, saved_annotations_modified=False,
                      warning='INTERIM: partial annotation, single annotator, not a result for claims')
conf = c8.run(ann, meta, synthetic=False)
OUT.mkdir(parents=True, exist_ok=True)
(OUT/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
(OUT/'results.md').write_text(e9.report(res), encoding='utf-8')
(OUT/'confidence.json').write_text(json.dumps(conf, ensure_ascii=False, indent=1), encoding='utf-8')
(OUT/'confidence.md').write_text(c8.report(conf), encoding='utf-8')
print(len(overridden), 'frames overridden in memory')
