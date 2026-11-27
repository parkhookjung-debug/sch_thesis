"""v77 evaluation of frozen pose models against v77 single-annotator labels (docs/eval_protocol_v76.md).

Per GT knee/ankle (complete frames only) -> one of: correct / opponent_swap / position_drift / missing / undecidable.
Modes: auto (prediction instances matched to GT athletes by body-box IoU), oracle_assignment (diagnostic: per GT
athlete the instance giving most correct joints; uses GT joints, never a deployable method). GT-box diagnostics come
from separate prediction files produced with GT boxes (eval_infer_v77 --action gtbox) and are scored in auto mode.
No result is valid unless the annotations are real human labels; synthetic inputs must be labelled synthetic."""
import argparse
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path
import random

JOINT_TYPES = {'knee': ('left_knee', 'right_knee'), 'ankle': ('left_ankle', 'right_ankle')}
THRESHOLDS = (0.05, 0.10)
SCORE_MIN = 0.3
IOU_MIN = 0.1
OUTCOMES = ('correct', 'opponent_swap', 'position_drift', 'missing', 'undecidable')


def iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0])); iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.


def dist(p, q):
    return math.hypot(p[0]-q[0], p[1]-q[1])


def diag(box):
    return math.hypot(box[2]-box[0], box[3]-box[1])


def match_athletes(gt_boxes, preds):
    """Max-total-IoU one-to-one assignment (brute force; <=2 GT athletes). Returns {athlete_id: pred index or None}."""
    ids = [a for a, b in gt_boxes.items() if b is not None]
    best, best_score = {a: None for a in gt_boxes}, -1.
    idx = list(range(len(preds)))
    for k in range(min(len(ids), len(idx)), -1, -1):
        for chosen in itertools.permutations(idx, k):
            for subset in itertools.combinations(ids, k):
                pairs = list(zip(subset, chosen))
                if any(iou(gt_boxes[a], preds[p]['box_xyxy']) < IOU_MIN for a, p in pairs): continue
                score = sum(iou(gt_boxes[a], preds[p]['box_xyxy']) for a, p in pairs)
                if score > best_score:
                    best_score = score; best = {a: None for a in gt_boxes}; best.update(dict(pairs))
    return best


def candidates(pred, jtype):
    if pred is None: return []
    return [(name, pred['lower'][name]['xy'], pred['lower'][name]['score']) for name in JOINT_TYPES[jtype]
            if pred['lower'][name]['score'] >= SCORE_MIN]


def unordered(gt_points, cands):
    """Assign GT points (list of (name, xy)) to candidate preds minimising total distance; unmatched -> None."""
    best, best_cost = {n: None for n, _ in gt_points}, float('inf')
    for k in range(min(len(gt_points), len(cands)), -1, -1):
        for g in itertools.combinations(range(len(gt_points)), k):
            for c in itertools.permutations(range(len(cands)), k):
                cost = sum(dist(gt_points[i][1], cands[j][1]) for i, j in zip(g, c)) + 1e9 * (len(gt_points) - k)
                if cost < best_cost:
                    best_cost = cost; best = {n: None for n, _ in gt_points}
                    best.update({gt_points[i][0]: cands[j] for i, j in zip(g, c)})
        if best_cost < float('inf'): break
    return best


def score_frame(frame, preds, thr, mode='auto'):
    """Return list of joint records for one annotated frame."""
    out = []
    athletes = {a['athlete_id']: a for a in frame['athletes']}
    usable = {a: (x['body_box'] if x['identity_visibility'] == 'identifiable' else None) for a, x in athletes.items()}
    transition = frame['shot_or_replay_transition'] is True
    assign = match_athletes(usable, preds)
    def classify(own, aid):
        other = 'B' if aid == 'A' else 'A'; recs = []
        a = athletes[aid]; box = usable[aid]
        for jtype in JOINT_TYPES:
            gts = [(n, a['keypoints'][n]) for n in JOINT_TYPES[jtype]]
            ok = [(n, p['xy']) for n, p in gts if p['occlusion'] in ('L0', 'L1', 'L2') and p['xy'] is not None]
            mine = unordered(ok, candidates(preds[own] if own is not None else None, jtype)) if box and not transition else {}
            opp_pred = preds[assign[other]] if assign.get(other) is not None else None
            opp_gt = [p['xy'] for n, p in ((n, athletes[other]['keypoints'][n]) for n in JOINT_TYPES[jtype]) if p['xy'] is not None] \
                if athletes[other]['identity_visibility'] == 'identifiable' else []
            for n, p in gts:
                rec = dict(athlete=aid, joint=n, joint_type=jtype, occlusion=p['occlusion'], lr_uncertain=a['lr_uncertain'],
                           position_name=frame.get('position_name'), source_frame_index=frame['source_frame_index'])
                if transition or box is None or p['occlusion'] not in ('L0', 'L1', 'L2') or p['xy'] is None:
                    rec.update(outcome='undecidable', score=None, norm_dist=None, position_hit=None); recs.append(rec); continue
                s = diag(box); m = mine.get(n)
                d = dist(p['xy'], m[1]) / s if m else None
                rec.update(score=m[2] if m else None, norm_dist=d)
                both = candidates(preds[own] if own is not None else None, jtype) + candidates(opp_pred, jtype)
                rec['position_hit'] = any(dist(p['xy'], c[1]) / s <= thr for c in both)
                if m and d <= thr: rec['outcome'] = 'correct'
                elif any(dist(p['xy'], c[1]) / s <= thr for c in candidates(opp_pred, jtype)) or \
                        (m and any(dist(m[1], q) / s <= thr for q in opp_gt)):
                    rec['outcome'] = 'opponent_swap'
                elif m is None: rec['outcome'] = 'missing'
                else: rec['outcome'] = 'position_drift'
                recs.append(rec)
        return recs
    for aid in ('A', 'B'):
        if mode == 'oracle_assignment' and usable[aid] is not None and not transition:
            options = [None] + list(range(len(preds)))
            best = max(options, key=lambda o: (sum(r['outcome'] == 'correct' for r in classify(o, aid)), o is not None))
            recs = classify(best, aid)
        else:
            recs = classify(assign.get(aid), aid)
        out.extend(recs)
    return out


def evaluate(annotations, predictions, meta, thr, mode='auto'):
    """annotations: {group: review doc}; predictions: {group: inference doc}; meta: {group: {condition, flags}}."""
    rows = []
    for g, review in annotations.items():
        pf = {f['source_frame_index']: f['people'] for f in predictions[g]['frames']}
        for f in review['frames']:
            if f['review_status'] != 'complete': continue
            for r in score_frame(f, pf[f['source_frame_index']], thr, mode):
                r.update(group=g, condition=meta[g]['condition'], referee='referee' in meta[g].get('flags', []))
                rows.append(r)
    return rows


def rate(rows, key='outcome', value='correct'):
    scored = [r for r in rows if r['outcome'] != 'undecidable']
    return (sum(r[key] == value for r in scored), len(scored))


def bootstrap(rows, n=2000, seed=0, key='outcome', value='correct'):
    by = defaultdict(list)
    for r in rows:
        if r['outcome'] != 'undecidable': by[r['group']].append(r[key] == value)
    groups = sorted(by); rng = random.Random(seed); stats = []
    if not groups: return None
    for _ in range(n):
        sample = [rng.choice(groups) for _ in groups]
        num = sum(sum(by[g]) for g in sample); den = sum(len(by[g]) for g in sample)
        if den: stats.append(num / den)
    stats.sort()
    return dict(lo=stats[int(0.025*len(stats))], hi=stats[int(0.975*len(stats))-1], groups=len(groups), resamples=len(stats))


def breakdown(rows, field):
    out = {}
    for v in sorted({str(r[field]) for r in rows}):
        sub = [r for r in rows if str(r[field]) == v]
        c, n = rate(sub)
        out[v] = dict(correct=c, scored=n, rate=c/n if n else None,
                      outcomes={o: sum(r['outcome'] == o for r in sub) for o in OUTCOMES},
                      position_hits=sum(bool(r['position_hit']) for r in sub if r['outcome'] != 'undecidable'))
    return out


def confidence_curve(rows, grid=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    scored = [r for r in rows if r['outcome'] != 'undecidable']
    out = []
    for t in grid:
        kept = [r for r in scored if r['score'] is not None and r['score'] >= t]
        out.append(dict(threshold=t, coverage=len(kept)/len(scored) if scored else None,
                        accuracy=sum(r['outcome'] == 'correct' for r in kept)/len(kept) if kept else None, kept=len(kept)))
    return out


def summarize(rows, label):
    c, n = rate(rows); pc = sum(bool(r['position_hit']) for r in rows if r['outcome'] != 'undecidable')
    return dict(label=label, joints=len(rows), scored=n, undecidable=len(rows)-n,
                ownership_position_rate=c/n if n else None, position_only_rate=pc/n if n else None,
                ownership_position_ci=bootstrap(rows), outcomes={o: sum(r['outcome'] == o for r in rows) for o in OUTCOMES},
                by_occlusion=breakdown(rows, 'occlusion'), by_condition=breakdown(rows, 'condition'),
                by_position=breakdown(rows, 'position_name'), by_joint_type=breakdown(rows, 'joint_type'),
                by_referee=breakdown(rows, 'referee'), confidence_curve=confidence_curve(rows))


def load_reviews(root):
    """Latest saved revision per group from review_app_v77 stores: root/<group>/reviewer_1/head.json."""
    out = {}
    for head in sorted(Path(root).glob('*/reviewer_1/head.json')):
        rev = json.loads(head.read_text(encoding='utf-8'))['revision']
        out[head.parent.parent.name] = json.loads((head.parent/'revisions'/f'{rev}.json').read_text(encoding='utf-8'))['review']
    return out


def run(annotations, pred_root, meta, models, synthetic):
    result = dict(synthetic=synthetic, warning='SYNTHETIC annotations: not a result' if synthetic else None,
                  protocol='docs/eval_protocol_v76.md', thresholds=THRESHOLDS, score_min=SCORE_MIN, iou_min=IOU_MIN, models={})
    for model in models:
        preds = {g: json.loads((Path(pred_root)/model/(g+'.json')).read_text(encoding='utf-8')) for g in annotations}
        result['models'][model] = {f'{mode}@{thr}': summarize(evaluate(annotations, preds, meta, thr, mode), f'{model} {mode} {thr}')
                                   for thr in THRESHOLDS for mode in ('auto', 'oracle_assignment')}
    return result


def report(result):
    lines = ['# v77 평가 결과' + (' — **합성 주석(SYNTHETIC), 결과 아님**' if result['synthetic'] else ''), '',
             '| 모델 | 모드@문턱 | 평가 관절 | 소유권+위치 | 95% CI(그룹) | 위치만 | 상대 혼입 | 위치 이탈 | 누락 | 판단 불가 |',
             '| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |']
    for m, res in result['models'].items():
        for k, s in res.items():
            ci = s['ownership_position_ci']; o = s['outcomes']
            f = lambda v: '-' if v is None else f'{v:.3f}'
            cis = '-' if not ci else '%.3f–%.3f' % (ci['lo'], ci['hi'])
            lines.append(f"| {m} | {k} | {s['scored']} | {f(s['ownership_position_rate'])} | {cis} | "
                         f"{f(s['position_only_rate'])} | {o['opponent_swap']} | {o['position_drift']} | {o['missing']} | {o['undecidable']} |")
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    base = Path('D:/Assign/JIUJITSU')
    p = argparse.ArgumentParser()
    p.add_argument('--annotations', type=Path, default=base/'data/annotations/eval_v77')
    p.add_argument('--predictions', type=Path, default=base/'data/derived/two_athlete/eval_inference_v77')
    p.add_argument('--screen', type=Path, default=base/'data/derived/two_athlete/segment_selection_v76/visual_screen_v76.json')
    p.add_argument('--models', nargs='+', default=['rtmo_rtmw', 'rtmo_l', 'rtmo_dwpose', 'yolo11x_pose'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--synthetic', action='store_true')
    a = p.parse_args()
    screen = json.loads(a.screen.read_text(encoding='utf-8'))
    meta = {g['source_group']: g for g in screen['groups'] if g['decision'] == 'include'}
    ann = load_reviews(a.annotations)
    if not ann: raise SystemExit('No saved annotations found; nothing to evaluate')
    res = run(ann, a.predictions, meta, a.models, a.synthetic)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (a.output/'results.md').write_text(report(res), encoding='utf-8')
    print(report(res))
