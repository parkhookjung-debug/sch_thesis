"""v90 step 2 (.venv): link RTMW keyframe instances to athletes by TRACKING identity through dense RTMO detections,
instead of matching against the (privileged) GT body boxes. Joints are the frozen RTMW keyframe outputs; only the
instance->athlete link changes. Evaluated with the v88 protocol (@0.05, hips+knees+ankles, merged annotations).

Init: at a start keyframe the athletes are identified once (the instance pair that best fits the GT joints, i.e. a
one-time "this is A, this is B" click). Tracking: Hungarian (2 tracks) on cost = (1 - box IoU) + upper-body keypoint
distance (nose..hips, score>=0.3) / track box diagonal, gated; a lost track coasts on its last state.
Variants (eval keyframes = every annotated keyframe except each group's first):
- reinit:   start at the previous annotated keyframe, track to this one (~2-6 s)
- once:     start only at the group's first annotated keyframe, track through the whole run
- keyonly:  'once' but using only the keyframes themselves (no dense frames) - shows what dense tracking adds
Baselines on the same frames: gt_box_iou (current auto protocol) and oracle (best instance per athlete).
Output: data/derived/two_athlete/track_v90/results.json + results.md"""
import collections
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import box_fix_v88 as BF

D = HERE.parent.parent/'data/derived/two_athlete'
DENSE = D/'track_v90/dense'
OUT = D/'track_v90'
UPPER = range(0, 13)
GATE = 1.6


def score_link(frame, preds, link, mode='auto'):
    orig = ev.match_athletes
    try:
        ev.match_athletes = lambda boxes, p: dict(link)
        rows = ev.score_frame(frame, preds, 0.05, mode)
    finally:
        ev.match_athletes = orig
    return [r for r in rows if r['outcome'] != 'undecidable']


def oracle_pair(frame, preds):
    """Best distinct instance pair for (A, B) by correct joints (ties: fewer swaps)."""
    opts = [None] + list(range(len(preds))); best, key = {'A': None, 'B': None}, None
    for i, j in itertools.product(opts, opts):
        if i is not None and i == j: continue
        rows = score_link(frame, preds, {'A': i, 'B': j})
        c = collections.Counter(r['outcome'] for r in rows); k = (c['correct'], -c['opponent_swap'])
        if key is None or k > key: best, key = {'A': i, 'B': j}, k
    return best


def kdist(a, b):
    """Mean upper-body keypoint distance / a's box diagonal over keypoints confident in both; None if <3 shared."""
    s = ev.diag(a['box']); d = [ev.dist(a['xy'][k], b['xy'][k]) for k in UPPER if a['kpt_scores'][k] >= 0.3 and b['kpt_scores'][k] >= 0.3]
    return sum(d) / len(d) / s if len(d) >= 3 else None


def cost(t, det):
    kd = kdist(t, det)
    return (1 - ev.iou(t['box'], det['box'])) + (kd if kd is not None else 0.5)


def step(tracks, people):
    """Assign detections to tracks A/B (distinct), gated; unmatched tracks coast. Returns new tracks."""
    best, bc = {}, float('inf')
    opts = [None] + list(range(len(people)))
    for i, j in itertools.product(opts, opts):
        if i is not None and i == j: continue
        pair = {'A': i, 'B': j}; c = 0.0
        for aid, k in pair.items():
            if tracks.get(aid) is None: c += 0 if k is None else 5; continue
            c += GATE if k is None else cost(tracks[aid], people[k])
        if c < bc: best, bc = pair, c
    new = {}
    for aid, k in best.items():
        if k is not None and tracks.get(aid) is not None and cost(tracks[aid], people[k]) <= GATE: new[aid] = dict(people[k], coast=0)
        else: new[aid] = dict(tracks[aid], coast=tracks[aid].get('coast', 0) + 1) if tracks.get(aid) else None
    return new


def as_det(p):
    """RTMW instance -> tracker detection (box + COCO-17 body keypoints; RTMW scores are logits, >=0.3 kept as confident)."""
    return dict(box=p['box_xyxy'], xy=p['xy'][:17], kpt_scores=p['scores'][:17])


def link_from_tracks(tracks, preds, rule='cost'):
    """Map tracks to RTMW keyframe instances. 'iou': IoU >= 0.5 with the tracked box (v90a);
    'cost': same gated tracking cost as between frames (box IoU + upper-body keypoints), distinct pair (v90b)."""
    link = {'A': None, 'B': None}
    if rule == 'iou':
        used = set()
        for aid in sorted('AB', key=lambda a: -(max((ev.iou(tracks[a]['box'], p['box_xyxy']) for p in preds), default=0) if tracks.get(a) else 0)):
            if not tracks.get(aid): continue
            cand = [(ev.iou(tracks[aid]['box'], p['box_xyxy']), k) for k, p in enumerate(preds) if k not in used]
            if cand:
                v, k = max(cand)
                if v >= 0.5: link[aid] = k; used.add(k)
        return link
    new = step({a: (dict(tr) if tr else None) for a, tr in tracks.items()}, [as_det(p) for p in preds])
    dets = [as_det(p) for p in preds]
    for aid in 'AB':
        if new.get(aid) and new[aid].get('coast', 0) == 0:
            link[aid] = next(k for k, d in enumerate(dets) if d['box'] == new[aid]['box'])
    return link


def click_pair(frame, preds):
    """One-time 'this is A, this is B': the distinct instance pair whose joints lie closest to the athletes'
    annotated joints (mean distance over joints both have, / athlete box diagonal; unmatched cost 1.0)."""
    ath = {a['athlete_id']: a for a in frame['athletes']}
    def d(aid, k):
        a = ath[aid]
        if k is None or not a['body_box']: return 1.0
        lw = preds[k]['lower']; ds = [ev.dist(p['xy'], lw[n]['xy']) for n, p in a['keypoints'].items() if p['xy'] and n in lw]
        return min(1.0, sum(ds) / len(ds) / ev.diag(a['body_box'])) if ds else 1.0
    opts = [None] + list(range(len(preds)))
    return min(({'A': i, 'B': j} for i, j in itertools.product(opts, opts) if i is None or i != j), key=lambda p: d('A', p['A']) + d('B', p['B']))


def init_tracks(frame, preds, dense_people):
    """One-time identification at a keyframe (click_pair) -> matching dense RTMO detections."""
    pair = click_pair(frame, preds); tr = {}
    for aid, k in pair.items():
        if k is None: tr[aid] = None; continue
        cand = [(ev.iou(preds[k]['box_xyxy'], p['box']), p) for p in dense_people]
        v, p = max(cand, key=lambda t: t[0]) if cand else (0, None)
        tr[aid] = dict(p, coast=0) if v >= 0.5 else None
    return tr


def run_track(frames_by_idx, order, start, end, frame0, preds0):
    tracks = init_tracks(frame0, preds0, frames_by_idx[start]['people'])
    for idx in order:
        if start < idx <= end: tracks = step(tracks, frames_by_idx[idx]['people'])
    return tracks


def tally(rows):
    c = collections.Counter(r['outcome'] for r in rows); n = len(rows)
    return dict(n=n, correct=c['correct'], rate=c['correct'] / n if n else None, opponent_swap=c['opponent_swap'],
                position_drift=c['position_drift'], missing=c['missing'])


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ann = e8.load_slot(BF.MERGED, 1)
    res = collections.defaultdict(list); per_group = {}
    with e9.with_hips():
        for dp in sorted(DENSE.glob('G*.json')):
            dd = json.loads(dp.read_text(encoding='utf-8')); g = dd['group']
            fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
            pred = {f['source_frame_index']: f['people'] for f in e9.add_hips(json.loads((D/'eval_inference_v77/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')))['frames']}
            byi = {f['frame']: f for f in dd['frames']}; order = sorted(byi); keys = [k for k in dd['annotated'] if k in byi]
            once = None
            for n, k in enumerate(keys):
                if n == 0: continue
                f = fr[k]; boxes = {a['athlete_id']: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for a in f['athletes']}
                res['gt_box_iou'] += [dict(r, group=g) for r in score_link(f, pred[k], ev.match_athletes(boxes, pred[k]))]
                res['oracle'] += [dict(r, group=g) for r in score_link(f, pred[k], oracle_pair(f, pred[k]))]
                t = run_track(byi, order, keys[n - 1], k, fr[keys[n - 1]], pred[keys[n - 1]])
                res['reinit_iou'] += [dict(r, group=g) for r in score_link(f, pred[k], link_from_tracks(t, pred[k], 'iou'))]
                res['reinit'] += [dict(r, group=g) for r in score_link(f, pred[k], link_from_tracks(t, pred[k]))]
                if once is None: once = run_track(byi, order, keys[0], k, fr[keys[0]], pred[keys[0]])
                else: once = _continue(once, byi, order, keys[n - 1], k)
                res['once'] += [dict(r, group=g) for r in score_link(f, pred[k], link_from_tracks(once, pred[k]))]
                ko = run_track(byi, [x for x in order if x in keys], keys[0], k, fr[keys[0]], pred[keys[0]])
                res['keyonly'] += [dict(r, group=g) for r in score_link(f, pred[k], link_from_tracks(ko, pred[k]))]
            per_group[g] = {v: tally([r for r in res[v] if r['group'] == g]) for v in res}
    out = dict(protocol='v88 merged annotations, RTMW keyframe joints, @0.05, hips+knees+ankles; eval keyframes exclude each group\'s first',
               groups=len(per_group), variants={v: tally(rows) | dict(group_ci=boot(rows)) for v, rows in res.items()},
               by_occlusion={v: {lv: tally([r for r in rows if r['occlusion'] == lv]) for lv in ('L0', 'L1', 'L2')} for v, rows in res.items()},
               per_group=per_group)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'results.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT/'results.md').write_text(report(out), encoding='utf-8')
    print(report(out))


def _continue(tracks, byi, order, start, end):
    for idx in order:
        if start < idx <= end: tracks = step(tracks, byi[idx]['people'])
    return tracks


def boot(rows, n=2000, seed=90):
    import random
    by = collections.defaultdict(list)
    for r in rows: by[r['group']].append(r['outcome'] == 'correct')
    gs = sorted(by); rng = random.Random(seed); v = []
    for _ in range(n):
        s = [x for g in (rng.choice(gs) for _ in gs) for x in by[g]]; v.append(sum(s) / len(s))
    v.sort(); return dict(lo=v[int(.025 * n)], hi=v[int(.975 * n) - 1], groups=len(gs))


NAMES = {'reinit_iou': '촘촘한 추적(직전 지정, 박스 겹침 연결 v90a)', 'gt_box_iou': '현재 방식: 정답 박스 겹침으로 연결', 'keyonly': '추적(키프레임끼리만, 한 번 지정)', 'once': '촘촘한 추적(처음 한 번 지정)',
         'reinit': '촘촘한 추적(직전 키프레임에서 지정)', 'oracle': '상한: 정답 연결'}


def report(o):
    L = ['# v90 추적 기반 선수 연결 실험 (RTMW, @0.05)', '', o['protocol'], f"그룹 {o['groups']}개", '',
         '| 연결 방법 | 판정 관절 | 선수+위치 정확도 (95% CI) | 상대 혼입 | 위치 이탈 | 누락 |', '| --- | ---: | --- | ---: | ---: | ---: |']
    for v in ('gt_box_iou', 'keyonly', 'once', 'reinit_iou', 'reinit', 'oracle'):
        if v not in o['variants']: continue
        t = o['variants'][v]; ci = t['group_ci']
        L.append(f"| {NAMES[v]} | {t['n']} | {t['rate']:.3f} ({ci['lo']:.3f}–{ci['hi']:.3f}) | {t['opponent_swap']} | {t['position_drift']} | {t['missing']} |")
    L += ['', '가림별 정확도 (L0 / L1 / L2):']
    for v in ('gt_box_iou', 'once', 'reinit', 'oracle'):
        b = o['by_occlusion'][v]; L.append(f"- {NAMES[v]}: " + ' / '.join(f"{b[l]['rate']:.3f}" if b[l]['rate'] is not None else '—' for l in ('L0', 'L1', 'L2')))
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    main()
