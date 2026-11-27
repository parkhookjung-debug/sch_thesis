"""v79 evaluation = eval_v78 with hips added to position/ownership metrics, plus a downstream 2D kinematic analysis:
projected knee angle (hip-knee-ankle) error vs GT and the share of angles built with an opponent's joint
(ownership-induced errors), by occlusion level. Projected 2D angles only; no clinical thresholds.
Valid only on real human annotations (v79 schema); synthetic inputs must be labelled synthetic."""
import argparse
from contextlib import contextmanager
import copy
import json
import math
from pathlib import Path
import random

import eval_v77 as ev
import eval_v78 as e8

HIP_INDEX = dict(left_hip=11, right_hip=12)          # same in COCO-17 and COCO-WholeBody-133
JOINT_TYPES_V79 = {'hip': ('left_hip', 'right_hip'), 'knee': ('left_knee', 'right_knee'), 'ankle': ('left_ankle', 'right_ankle')}
OCC_RANK = {'L0': 0, 'L1': 1, 'L2': 2}
ANGLE_BANDS = (10.0, 20.0)


@contextmanager
def with_hips():
    old = ev.JOINT_TYPES
    ev.JOINT_TYPES = JOINT_TYPES_V79
    try: yield
    finally: ev.JOINT_TYPES = old


def add_hips(pred_doc):
    """Map hips from the stored full keypoint arrays into each person's `lower` dict (copy; source untouched)."""
    doc = copy.deepcopy(pred_doc)
    for f in doc['frames']:
        for p in f['people']:
            for name, i in HIP_INDEX.items():
                p['lower'][name] = dict(xy=[float(v) for v in p['xy'][i]], score=float(p['scores'][i]))
    return doc


def evaluate(annotations, predictions, meta, thr, mode='auto', matching='unordered'):
    with with_hips():
        return e8.evaluate(annotations, {g: add_hips(d) for g, d in predictions.items()}, meta, thr, mode, matching)


# ---------- 2D knee angle ----------
def angle(h, k, a):
    v1 = (h[0]-k[0], h[1]-k[1]); v2 = (a[0]-k[0], a[1]-k[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0: return None
    c = max(-1., min(1., (v1[0]*v2[0] + v1[1]*v2[1]) / (n1*n2)))
    return math.degrees(math.acos(c))


def chain(kp, side):
    return [kp[f'{side}_{j}'] for j in ('hip', 'knee', 'ankle')]


def knee_angles(annotations, predictions, meta, thr=0.05):
    """One record per GT athlete-side whose hip, knee and ankle all have coordinates (L0-L2) in a complete frame."""
    recs = []
    for g, review in annotations.items():
        pf = {f['source_frame_index']: add_hips(dict(frames=[f]))['frames'][0]['people'] for f in predictions[g]['frames']}
        for f in review['frames']:
            if f['review_status'] != 'complete' or f['shot_or_replay_transition'] is True: continue
            ath = {a['athlete_id']: a for a in f['athletes']}
            boxes = {x: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for x, a in ath.items()}
            preds = pf[f['source_frame_index']]
            assign = ev.match_athletes(boxes, preds)
            for aid, a in ath.items():
                if boxes[aid] is None: continue
                other = 'B' if aid == 'A' else 'A'
                s = ev.diag(boxes[aid])
                opp = [p['xy'] for p in ath[other]['keypoints'].values() if p['xy'] is not None] if boxes[other] else []
                own = preds[assign[aid]] if assign.get(aid) is not None else None
                for side in ('left', 'right'):
                    gt = chain(a['keypoints'], side)
                    if any(p['xy'] is None or p['occlusion'] not in OCC_RANK for p in gt): continue
                    gang = angle(*[p['xy'] for p in gt])
                    if gang is None: continue
                    level = max((p['occlusion'] for p in gt), key=OCC_RANK.get)
                    rec = dict(group=g, condition=meta[g]['condition'], activity=meta[g].get('activity'), attire=meta[g].get('attire'),
                               athlete=aid, side=side, occlusion=level, lr_uncertain=a['lr_uncertain'], gt_angle=gang,
                               pred_angle=None, abs_error=None, available=False, opponent_sourced=False)
                    if own is not None:
                        sides = ('left', 'right') if a['lr_uncertain'] else (side,)
                        best = None
                        for ps in sides:
                            pj = [own['lower'][f'{ps}_{j}'] for j in ('hip', 'knee', 'ankle')]
                            if any(q['score'] < ev.SCORE_MIN for q in pj): continue
                            cost = sum(ev.dist(q['xy'], p['xy']) for q, p in zip(pj, gt))
                            if best is None or cost < best[0]: best = (cost, pj)
                        if best:
                            pj = best[1]; pang = angle(*[q['xy'] for q in pj])
                            if pang is not None:
                                rec.update(available=True, pred_angle=pang, abs_error=abs(pang-gang))
                                rec['opponent_sourced'] = any(
                                    any(ev.dist(q['xy'], o) / s <= thr for o in opp) and ev.dist(q['xy'], p['xy']) / s > thr
                                    for q, p in zip(pj, gt))
                    recs.append(rec)
    return recs


def angle_summary(recs, n_boot=2000, seed=0):
    def block(sub):
        av = [r for r in sub if r['available']]
        errs = sorted(r['abs_error'] for r in av)
        out = dict(instances=len(sub), available=len(av), unavailable=len(sub)-len(av),
                   median_abs_error=errs[len(errs)//2] if errs else None,
                   opponent_sourced=sum(r['opponent_sourced'] for r in av),
                   opponent_sourced_rate=sum(r['opponent_sourced'] for r in av)/len(av) if av else None,
                   median_abs_error_opponent_sourced=(lambda e: e[len(e)//2] if e else None)(sorted(r['abs_error'] for r in av if r['opponent_sourced'])),
                   median_abs_error_own=(lambda e: e[len(e)//2] if e else None)(sorted(r['abs_error'] for r in av if not r['opponent_sourced'])),
                   groups=len({r['group'] for r in sub}))
        for b in ANGLE_BANDS:
            out[f'within_{int(b)}deg_of_all'] = sum(r['available'] and r['abs_error'] <= b for r in sub)/len(sub) if sub else None
        # group bootstrap for 'within 20 deg of all instances' (unavailable counts as failure)
        by = {}
        for r in sub: by.setdefault(r['group'], []).append(r['available'] and r['abs_error'] <= ANGLE_BANDS[1])
        if len(by) >= e8.MIN_GROUPS_FOR_CI:
            rng = random.Random(seed); gs = sorted(by); st = []
            for _ in range(n_boot):
                smp = [rng.choice(gs) for _ in gs]; den = sum(len(by[x]) for x in smp)
                if den: st.append(sum(sum(by[x]) for x in smp)/den)
            st.sort(); out['within_20deg_ci'] = dict(lo=st[int(.025*len(st))], hi=st[int(.975*len(st))-1])
        else:
            out['within_20deg_ci'] = None
        return out
    res = dict(all=block(recs), note='projected 2D knee angle at the knee (hip-knee-ankle); not anatomical flexion; no clinical thresholds')
    res['by_occlusion'] = {lv: block([r for r in recs if r['occlusion'] == lv]) for lv in ('L0', 'L1', 'L2') if any(r['occlusion'] == lv for r in recs)}
    res['by_condition'] = {c: block([r for r in recs if r['condition'] == c]) for c in sorted({r['condition'] for r in recs})}
    return res


def run(annotations, pred_root, meta, models, synthetic):
    result = dict(synthetic=synthetic, warning='SYNTHETIC annotations: not a result' if synthetic else None,
                  protocol='docs/eval_protocol_v76.md + docs/eval_protocol_v79.md (hips, knee angle)', thresholds=ev.THRESHOLDS, models={})
    for model in models:
        preds = {g: json.loads((Path(pred_root)/model/(g+'.json')).read_text(encoding='utf-8')) for g in annotations}
        res = {}
        for thr in ev.THRESHOLDS:
            for mode in ('auto', 'oracle_assignment'):
                res[f'{mode}@{thr}'] = e8.summarize(evaluate(annotations, preds, meta, thr, mode), f'{model} {mode} {thr}')
            res[f'auto_ordered_side@{thr}'] = e8.summarize(evaluate(annotations, preds, meta, thr, 'auto', 'ordered'), f'{model} ordered {thr}')
        result['models'][model] = res
        result.setdefault('knee_angle_2d', {})[model] = angle_summary(knee_angles(annotations, preds, meta))
    return result


def agreement(rev1, rev2, threshold=0.05):
    with with_hips():
        return e8.agreement(rev1, rev2, threshold)


def report(result):
    lines = [e8.report(result).rstrip(), '', '## 2D 무릎 각도(투영각, 임상 기준 없음)', '',
             '| 모델 | 각도 사례 | 계산 가능 | 오차 중앙값(°) | 20° 이내/전체 | 상대 관절 사용 비율 | L2 오차 중앙값 |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    f = lambda v, d=1: '-' if v is None else (f'{v:.{d}f}')
    for m, k in result.get('knee_angle_2d', {}).items():
        a = k['all']; l2 = k['by_occlusion'].get('L2', {})
        lines.append(f"| {m} | {a['instances']} | {a['available']} | {f(a['median_abs_error'])} | {f(a['within_20deg_of_all'], 3)} | "
                     f"{f(a['opponent_sourced_rate'], 3)} | {f(l2.get('median_abs_error'))} |")
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    base = Path('D:/Assign/JIUJITSU')
    p = argparse.ArgumentParser()
    p.add_argument('--annotations', type=Path, default=base/'data/annotations/eval_v79')
    p.add_argument('--predictions', type=Path, default=base/'data/derived/two_athlete/eval_inference_v77')
    p.add_argument('--meta', type=Path, default=base/'data/derived/two_athlete/segment_selection_v76/group_meta_v78.json')
    p.add_argument('--models', nargs='+', default=['rtmo_rtmw', 'rtmo_l', 'rtmo_dwpose', 'yolo11x_pose'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--synthetic', action='store_true')
    a = p.parse_args()
    meta = {g: v for g, v in json.loads(a.meta.read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = e8.load_slot(a.annotations, 1)
    if not ann: raise SystemExit('No saved annotations found; nothing to evaluate')
    res = run(ann, a.predictions, meta, a.models, a.synthetic)
    second = e8.load_slot(a.annotations, 2)
    res['agreement'] = {g: agreement(ann[g], second[g]) for g in second if g in ann}
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (a.output/'results.md').write_text(report(res), encoding='utf-8')
    print(report(res))
