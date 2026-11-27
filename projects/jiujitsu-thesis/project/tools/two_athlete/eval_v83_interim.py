"""v83 INTERIM evaluation on the frames annotated so far (complete frames only, annotator 1). Not a result for claims.
Same frozen models/settings as eval_v80 (+ GT-box oracle files tagged _interim_v83). Output: data/derived/two_athlete/eval_v83_interim."""
import json
from pathlib import Path

import eval_v78 as e8
import eval_v79 as e9
import eval_v82_conf as c8

D = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
OUT = D/'eval_v83_interim'
ROOTS = {'rtmo_rtmw': D/'eval_inference_v77', 'rtmo_l': D/'eval_inference_v77', 'rtmo_dwpose': D/'eval_inference_v77',
         'yolo11x_pose': D/'eval_inference_v77', 'vitpose_b': D/'eval_inference_v80', 'pmpose_s': D/'eval_inference_v80',
         'bmp_v2': D/'eval_inference_v80', 'rtmw_gtbox_interim_v83': D/'eval_inference_v77', 'dwpose_gtbox_interim_v83': D/'eval_inference_v77'}

meta = {g: v for g, v in json.loads((D/'segment_selection_v76/group_meta_v82.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
ann = {g: r for g, r in e8.load_slot(Path('D:/Assign/JIUJITSU/data/annotations/eval_v79'), 1).items()
       if any(f['review_status'] == 'complete' for f in r['frames'])}
frames = {g: sum(f['review_status'] == 'complete' for f in r['frames']) for g, r in ann.items()}
res = None
for m, root in ROOTS.items():
    r = e9.run(ann, root, meta, [m], synthetic=False)
    if res is None: res = r
    else: res['models'].update(r['models']); res['knee_angle_2d'].update(r['knee_angle_2d'])
res['interim'] = dict(frames_by_group=frames, total_frames=sum(frames.values()), groups=len(frames),
                      warning='INTERIM: partial annotation, single annotator, not a result for claims')
conf = c8.run(ann, meta, synthetic=False)
OUT.mkdir(parents=True, exist_ok=True)
(OUT/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
(OUT/'results.md').write_text(e9.report(res), encoding='utf-8')
(OUT/'confidence.json').write_text(json.dumps(conf, ensure_ascii=False, indent=1), encoding='utf-8')
(OUT/'confidence.md').write_text(c8.report(conf), encoding='utf-8')
print(frames)
