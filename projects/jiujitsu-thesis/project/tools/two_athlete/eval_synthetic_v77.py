"""SYNTHETIC smoke test of the v77 evaluation pipeline on the real 250 keyframes and real model outputs.
Fake 'annotations' are built from YOLO11x-pose detections + noise + random occlusion levels. They are NOT labels and
every output produced here is marked synthetic. Purpose: prove the end-to-end code path runs; numbers are meaningless."""
import hashlib
import json
from pathlib import Path
import random

from eval_v77 import report, run
from landmark_review_v77 import blank_review, validate_review

BASE = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
OUT = BASE/'eval_v77_SYNTHETIC_smoke'
rng = random.Random(77)
screen = json.loads((BASE/'segment_selection_v76/visual_screen_v76.json').read_text(encoding='utf-8'))
meta = {g['source_group']: g for g in screen['groups'] if g['decision'] == 'include'}
positions = ['ashi_garami', 'outside_ashi', 'saddle', 'fifty_fifty', 'other_entanglement', 'non_entanglement']
ann = {}
for g in sorted(meta):
    manifest = json.loads((BASE/'eval_keyframes_v77/packets'/g/'manifest.json').read_text(encoding='utf-8'))
    yolo = {f['source_frame_index']: f['people'] for f in json.loads((BASE/'eval_inference_v77/yolo11x_pose'/(g+'.json')).read_text(encoding='utf-8'))['frames']}
    r = blank_review(manifest); r['reviewer_id'] = 'SYNTHETIC'; r['synthetic'] = True
    for f, im in zip(r['frames'], manifest['images']):
        people = sorted(yolo[f['source_frame_index']], key=lambda p: -(p['box_xyxy'][2]-p['box_xyxy'][0])*(p['box_xyxy'][3]-p['box_xyxy'][1]))[:2]
        f.update(review_status='complete', shot_or_replay_transition=rng.random() < 0.03, position_name=rng.choice(positions))
        for a, p in zip(f['athletes'], people + [None]*(2-len(people))):
            if p is None:
                a.update(identity_visibility='not_visible')
                for k in a['keypoints'].values(): k.update(occlusion='L3')
                continue
            b = p['box_xyxy']; s = ((b[2]-b[0])**2 + (b[3]-b[1])**2) ** 0.5
            a.update(identity_visibility='identifiable', body_box=[max(0., b[0]), max(0., b[1]), min(im['width'], b[2]), min(im['height'], b[3])],
                     lr_uncertain=rng.random() < 0.2)
            if not a['body_box'][0] < a['body_box'][2] or not a['body_box'][1] < a['body_box'][3]:
                a.update(identity_visibility='uncertain', body_box=None)
            for j, k in a['keypoints'].items():
                occ = rng.choices(['L0', 'L1', 'L2', 'L3'], [5, 2, 2, 1])[0]
                xy = [p['lower'][j]['xy'][0] + rng.gauss(0, 0.03*s), p['lower'][j]['xy'][1] + rng.gauss(0, 0.03*s)]
                ok = a['identity_visibility'] == 'identifiable' and occ != 'L3' and 0 <= xy[0] < im['width'] and 0 <= xy[1] < im['height']
                k.update(occlusion=occ if ok else 'L3', xy=xy if ok else None)
    validate_review(r, manifest)
    ann[g] = r
# store in review_app_v77 layout so the gtbox oracle path can read it too
for g, r in ann.items():
    d = OUT/'annotations'/g/'reviewer_1'; (d/'revisions').mkdir(parents=True, exist_ok=True)
    data = json.dumps(dict(parent_revision=None, saved_at='SYNTHETIC', review=r), ensure_ascii=False, sort_keys=True).encode('utf-8') + b'\n'
    rev = hashlib.sha256(data).hexdigest(); (d/'revisions'/f'{rev}.json').write_bytes(data)
    (d/'head.json').write_text(json.dumps(dict(revision=rev)), encoding='utf-8')
res = run(ann, BASE/'eval_inference_v77', meta, ['rtmo_rtmw', 'rtmo_l', 'rtmo_dwpose', 'yolo11x_pose'], synthetic=True)
(OUT/'results_SYNTHETIC.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
(OUT/'results_SYNTHETIC.md').write_text(report(res), encoding='utf-8')
(OUT/'README.md').write_text('# SYNTHETIC — 결과 아님\n\n가짜 주석(YOLO 출력+잡음+무작위 가림)으로 평가 코드 경로만 확인한 산출물. 논문 수치로 쓰지 않는다.\n', encoding='utf-8')
print(report(res))
