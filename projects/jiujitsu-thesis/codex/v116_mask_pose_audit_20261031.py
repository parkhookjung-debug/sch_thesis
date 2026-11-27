"""Read-only CPU diagnostics per mask_pose_audit_protocol_20261031.md."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(r'D:\Assign\JIUJITSU')
BASE = ROOT / 'data/derived/two_athlete'
F = BASE / 'followup13_v116'
sys.path.insert(0, str(ROOT / 'tools/two_athlete'))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9

LOWER = tuple(n for names in e9.JOINT_TYPES_V79.values() for n in names)
PACK = {'dev': BASE/'eval_keyframes_v79/packets', 'holdout': BASE/'holdout_v96/packets'}
ann = e8.load_slot(BASE/'eval_v98_merged/v99_38g/annotations', 1)
old_match = ev.match_athletes
counts = Counter()
by_joint = defaultdict(Counter)
swap_evidence = Counter()
membership = {str(radius): defaultdict(Counter) for radius in (0, 5)}
visible_gt = {str(radius): defaultdict(Counter) for radius in (0, 5)}
details = []
groups, frames = set(), set()

def fixed(gt, preds):
    return {aid: (i if gt[aid] is not None else None) for i, aid in enumerate('AB')}

def empty():
    return dict(box_xyxy=[0, 0, 1, 1], lower={n: dict(xy=[0, 0], score=0) for n in LOWER})

def inside(mask, xy):
    x, y = (int(round(float(v))) for v in xy)
    return bool(0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x])

try:
    ev.match_athletes = fixed
    with e9.with_hips():
        for ds in ('dev', 'holdout'):
            for pf in sorted((F/'prompts'/ds).glob('*.json')):
                pr = json.loads(pf.read_text(encoding='utf-8'))
                g = pr['group']
                assert int(g[1:]) < 81
                groups.add(g)
                af = {f['source_frame_index']: f for f in ann[g]['frames']}
                pred = json.loads((F/'pose/P1_T1n5'/ds/f'{g}.json').read_text(encoding='utf-8'))['frames']
                for k in pr['scored_keyframes']:
                    frames.add((g, k))
                    fr = af[k]
                    rec = pred.get(str(k), {})
                    people = [rec[a] if rec.get(a, {}).get('mode') not in (None, 'none') else empty() for a in 'AB']
                    ar = {a['athlete_id']: a for a in fr['athletes']}
                    scored = ev.score_frame(fr, people, .05)
                    lab = cv2.imread(str(F/'track/T1n5'/ds/g/f'kf_{k:05d}.png'), cv2.IMREAD_GRAYSCALE)
                    assert lab is not None, (g, k)
                    image = cv2.imdecode(np.fromfile(PACK[ds]/g/'frames'/f'{k:05d}.png', np.uint8), cv2.IMREAD_COLOR)
                    assert image is not None, (g, k)
                    if lab.shape != image.shape[:2]:
                        lab = cv2.resize(lab, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
                    masks = {}
                    for radius in (0, 5):
                        masks[radius] = {}
                        for aid, bit in (('A', 1), ('B', 2)):
                            m = ((lab & bit) > 0).astype(np.uint8)
                            masks[radius][aid] = cv2.dilate(m, np.ones((11,11), np.uint8)) if radius else m
                    assigned = {}
                    for aid, idx in (('A', 0), ('B', 1)):
                        for typ, names in ev.JOINT_TYPES.items():
                            gt = [(n, ar[aid]['keypoints'][n]['xy']) for n in names
                                  if ar[aid]['keypoints'][n]['occlusion'] in ('L0','L1','L2') and ar[aid]['keypoints'][n]['xy'] is not None]
                            assigned[aid, typ] = ev.unordered(gt, ev.candidates(people[idx], typ))
                    for r in scored:
                        outcome = r['outcome']
                        if outcome == 'undecidable':
                            continue
                        counts[outcome] += 1
                        by_joint[r['joint_type']][outcome] += 1
                        aid, name, typ = r['athlete'], r['joint'], r['joint_type']
                        opp = 'B' if aid == 'A' else 'A'
                        idx, oi = 'AB'.index(aid), 'AB'.index(opp)
                        target = ar[aid]['keypoints'][name]
                        matched = assigned[aid, typ].get(name)
                        row = dict(group=g, frame=k, athlete=aid, joint=name, outcome=outcome, occlusion=r['occlusion'])
                        for radius in (0, 5):
                            if matched is not None:
                                own_in = inside(masks[radius][aid], matched[1])
                                opp_in = inside(masks[radius][opp], matched[1])
                                flag = f'own={int(own_in)},opponent={int(opp_in)}'
                                membership[str(radius)][outcome][flag] += 1
                                row[f'prediction_masks_r{radius}'] = flag
                            else:
                                membership[str(radius)][outcome]['no_matched_prediction'] += 1
                            if target['occlusion'] == 'L0':
                                flag = 'own_mask_contains_visible_gt' if inside(masks[radius][aid], target['xy']) else 'own_mask_misses_visible_gt'
                                visible_gt[str(radius)][outcome][flag] += 1
                        if outcome == 'opponent_swap':
                            scale = ev.diag(ar[aid]['body_box'])
                            opp_gt = [ar[opp]['keypoints'][n]['xy'] for n in ev.JOINT_TYPES[typ]
                                      if ar[opp]['keypoints'][n]['xy'] is not None] if ar[opp]['identity_visibility'] == 'identifiable' else []
                            direct = bool(matched is not None and any(ev.dist(matched[1], xy)/scale <= .05 for xy in opp_gt))
                            reverse = any(ev.dist(target['xy'], c[1])/scale <= .05 for c in ev.candidates(people[oi], typ))
                            assert direct or reverse, row
                            evidence = 'both' if direct and reverse else 'own_prediction_hits_opponent' if direct else 'own_gt_recovered_in_opponent_slot_only'
                            swap_evidence[evidence] += 1
                            row['swap_evidence'] = evidence
                        details.append(row)
finally:
    ev.match_athletes = old_match

assert counts == Counter(correct=846, opponent_swap=119, position_drift=144, missing=114), counts
assert len(groups) == 35 and sum(counts.values()) == 1223
out = dict(protocol='mask_pose_audit_protocol_20261031.md', reproduced=True, groups=len(groups),
           evaluated_frames=len(frames), counts=dict(counts), by_joint={k:dict(v) for k,v in by_joint.items()},
           swap_evidence=dict(swap_evidence),
           prediction_mask_membership={rad:{o:dict(v) for o,v in c.items()} for rad,c in membership.items()},
           visible_gt_own_mask_membership={rad:{o:dict(v) for o,v in c.items()} for rad,c in visible_gt.items()},
           note='Exploratory development diagnostics. Masks are prediction masks, not ground truth. No causal module attribution or success test.',
           rows=details)
Path(__file__).with_suffix('.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k!='rows'}, ensure_ascii=False, indent=2))
