"""v119 Click-Pose stages A2 and B (.venv-clickpose, GPU; plan docs/followup16_plan_v119.md addendum 2). Clicks are simulated from ground truth (L0 knees/ankles).
Usage: cp_stage.py a2 | b.  Output: followup16_v119/{stage_a2_clickpose.json, inference/cp_<cond>/<g>.json, clicks_cp.json}. Never touches G81+."""
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent/'models_v108')); sys.path.insert(0, str(HERE.parent))
import cp_common as C
import eval_v77 as ev
import eval_v78 as e8
import infer as I

OUT = C.OUT; B = I.B
COCO = dict(left_knee=13, right_knee=14, left_ankle=15, right_ankle=16)
LOWER = dict(left_hip=11, right_hip=12, left_knee=13, right_knee=14, left_ankle=15, right_ankle=16)


def frames():
    meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(B/'annotations', 1).items() if g in meta}
    assert not any(g in {f'G{i}' for i in range(81, 200)} for g in ann)
    for g in sorted(ann):
        pk = I.packet(g)
        for f in ann[g]['frames']:
            if f['review_status'] != 'complete' or f['shot_or_replay_transition'] is True: continue
            yield g, f['source_frame_index'], pk, f


def read(pk, i):
    return cv2.cvtColor(cv2.imdecode(np.fromfile(pk/'frames'/f'{i:05d}.png', np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def link(f, inst):
    boxes = {a['athlete_id']: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for a in f['athletes']}
    return ev.match_athletes(boxes, [dict(box_xyxy=p['box_xyxy'], detector_score=p['score']) for p in inst])


def l0(a):
    return {n: a['keypoints'][n]['xy'] for n in COCO if a['keypoints'][n]['occlusion'] == 'L0' and a['keypoints'][n]['xy'] is not None}


def best(inst, box):
    """instance whose box matches the clicked athlete best"""
    return max(range(len(inst)), key=lambda i: ev.iou(inst[i]['box_xyxy'], box)) if inst else None


def doc_people(inst):
    return [I.person(p['box_xyxy'], p['score'], p['xy'], [p['score']] * 17, 'coco17') for p in inst]


def a2(model):
    fr = list(frames()); random.Random(119).shuffle(fr); rows = []; used = 0
    for g, i, pk, f in fr:
        if used >= 20: break
        ath = {a['athlete_id']: a for a in f['athletes']}; rgb = read(pk, i); i0 = C.run(model, rgb)
        ln = link(f, i0)
        if ln.get('A') is None or ln.get('B') is None: continue
        c = [(t, n) for t, o in (('A', 'B'), ('B', 'A')) for n in l0(ath[t]) if n in l0(ath[o])]
        if not c: continue
        t, n = c[0]; o = 'B' if t == 'A' else 'A'; ib, ob = ln[t], ln[o]; j = COCO[n]; boxt, boxo = i0[ib]['box_xyxy'], i0[ob]['box_xyxy']
        for kind, xy in (('right', l0(ath[t])[n]), ('other', l0(ath[o])[n])):
            i1 = C.run(model, rgb, [dict(box_xyxy=boxt, clicks={j: tuple(xy)})], 1); bt, bo = best(i1, boxt), best(i1, boxo)
            if bt is None: continue
            mv = lambda a_, b_: float(np.median(np.linalg.norm(a_[11:17] - b_[11:17], axis=1)))
            rows.append(dict(g=g, f=i, kind=kind, before=float(np.linalg.norm(i0[ib]['xy'][j] - xy)), after=float(np.linalg.norm(i1[bt]['xy'][j] - xy)),
                             move_target=mv(i1[bt]['xy'], i0[ib]['xy']), move_other=mv(i1[bo]['xy'], i0[ob]['xy']) if bo is not None else None))
        used += 1
    a = [r for r in rows if r['kind'] == 'right']; res = dict(n=len(a), within_2px=sum(r['after'] <= 2 for r in a) / max(1, len(a)), median_before=float(np.median([r['before'] for r in a])), median_after=float(np.median([r['after'] for r in a])),
                                                               median_move_target=float(np.median([r['move_target'] for r in a])), median_move_other=float(np.median([r['move_other'] for r in a if r['move_other'] is not None])))
    res['a2_pass'] = res['within_2px'] >= 0.9 and res['median_move_other'] < res['median_move_target']; res['rows'] = rows
    (OUT/'stage_a2_clickpose.json').write_text(json.dumps(res, indent=1)); print({k: v for k, v in res.items() if k != 'rows'}, flush=True)
    return res['a2_pass']


def b(model):
    docs = {c: {} for c in ('cp_J0', 'cp_J1', 'cp_J2', 'cp_J2over')}; clicks = {}; t0 = time.time(); n = 0
    for g, i, pk, f in frames():
        rgb = read(pk, i); i0 = C.run(model, rgb); ln = link(f, i0); ath = {a['athlete_id']: a for a in f['athletes']}; ov = [dict(p, xy=p['xy'].copy()) for p in i0]; sel = []
        for aid, a in ath.items():
            ib = ln.get(aid)
            if ib is None or a['lr_uncertain']: continue
            c = l0(a); order = sorted(c, key=lambda nm: -float(np.linalg.norm(i0[ib]['xy'][COCO[nm]] - np.array(c[nm]))))[:2]
            if not order: continue
            clicks.setdefault(g, {}).setdefault(str(i), {})[aid] = order; sel.append((i0[ib]['box_xyxy'], [(COCO[nm], tuple(c[nm])) for nm in order]))
            for nm in order: ov[ib]['xy'][COCO[nm]] = c[nm]
        res = dict(cp_J0=i0, cp_J2over=ov)
        res['cp_J1'] = C.run(model, rgb, [dict(box_xyxy=bx, clicks={j: xy for j, xy in s[:1]}) for bx, s in sel], 1) if sel else i0
        res['cp_J2'] = C.run(model, rgb, [dict(box_xyxy=bx, clicks={j: xy for j, xy in s}) for bx, s in sel], 2) if sel else i0
        for c_, inst in res.items(): docs[c_].setdefault(g, []).append(dict(source_frame_index=i, people=doc_people(inst)))
        n += 1
        if n % 25 == 0: print(dict(frames=n, sec=round(time.time() - t0), gpu_c=I.guard()), flush=True)
    for c_, d in docs.items():
        od = OUT/'inference'/c_; od.mkdir(parents=True, exist_ok=True)
        for g, rows in d.items(): (od/f'{g}.json').write_text(json.dumps(dict(schema='eval-inference-v119', model=c_, source_group=g, frames=rows, not_ground_truth=True), ensure_ascii=False), encoding='utf-8')
    (OUT/'clicks_cp.json').write_text(json.dumps(clicks), encoding='utf-8'); print('done', n, round(time.time() - t0), flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8'); m, _ = C.load()
    if sys.argv[1] == 'a2': sys.exit(0 if a2(m) else 3)
    b(m)
