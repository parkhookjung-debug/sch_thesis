"""v90 step 4 (.venv): LEG-level reassignment. Instead of linking whole RTMW instances to athletes, keep four leg
slots (A1, A2, B1, B2; leg = hip-knee-ankle) and, frame by frame from the previous annotated keyframe, assign every
candidate leg in the frame (each detection's left and right leg, dense RTMW) to the slots by
  cost = continuity (mean joint distance to the slot's last position) + LAMBDA * anchor (candidate hip to that
         athlete's tracked hip centre), all / scale (tracked box diagonal); unassigned slot = GATE, slot keeps state.
Athlete bodies are tracked as in track_link_v90 (upper-body cost on dense RTMO detections).
Init at the previous keyframe = the same one-time A/B pick (click_pair) -> that instance's two legs per athlete.
At the evaluated keyframe the candidates are the frozen keyframe RTMW instances (same as the main evaluation),
and the result is two synthetic instances (A's two legs, B's two legs) scored with the v88 protocol.
Output: data/derived/two_athlete/track_v90/legs_results.json + legs_results.md"""
import collections
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import box_fix_v88 as BF
import track_link_v90 as T

RTMW = T.D/'track_v90/dense_rtmw'
SIDES = (('left_hip', 'left_knee', 'left_ankle'), ('right_hip', 'right_knee', 'right_ankle'))
SLOTS = ('A1', 'A2', 'B1', 'B2')
LAMBDA, GATE, SMIN = 0.5, 0.6, 0.3


def legs_of(lower):
    """lower {joint: {xy, score}} -> two legs [(hip, knee, ankle) xy or None]."""
    return [tuple((lower[n]['xy'] if n in lower and lower[n]['score'] >= SMIN else None) for n in side) for side in SIDES]


def leg_dist(a, b):
    d = [ev.dist(p, q) for p, q in zip(a, b) if p is not None and q is not None]
    return sum(d) / len(d) if d else None


def hip_centre(det_legs):
    hips = [l[0] for l in det_legs if l[0] is not None]
    return [sum(h[0] for h in hips) / len(hips), sum(h[1] for h in hips) / len(hips)] if hips else None


def assign(slots, cands, anchors, scale):
    """Min-cost distinct assignment of slots -> candidate legs (or None). Brute-force DFS with bound."""
    C = {}
    for s in SLOTS:
        for j, c in enumerate(cands):
            cont = leg_dist(slots[s], c) if slots.get(s) else None
            anc = ev.dist(c[0], anchors[s[0]]) if (c[0] is not None and anchors.get(s[0])) else None
            if cont is None and anc is None: continue
            C[s, j] = ((cont if cont is not None else 0.5 * scale) + LAMBDA * (anc if anc is not None else 0.5 * scale)) / scale
    best = [float('inf'), None]
    def dfs(i, used, cost, pick):
        if cost >= best[0]: return
        if i == len(SLOTS): best[0], best[1] = cost, dict(pick); return
        s = SLOTS[i]
        for j in range(len(cands)):
            if j not in used and (s, j) in C and C[s, j] <= GATE:
                pick[s] = j; dfs(i + 1, used | {j}, cost + C[s, j], pick); del pick[s]
        dfs(i + 1, used, cost + GATE, pick)
    dfs(0, frozenset(), 0.0, {})
    return best[1] or {}


def update(slots, pick, cands):
    new = dict(slots)
    for s, j in pick.items():
        old = slots.get(s) or (None, None, None)
        new[s] = tuple(c if c is not None else o for c, o in zip(cands[j], old))
    return new


def to_instance(slots, aid, box):
    lower = {}
    for s, side in zip((aid + '1', aid + '2'), SIDES):
        leg = slots.get(s)
        for n, xy in zip(side, leg or (None, None, None)):
            lower[n] = dict(xy=list(xy) if xy is not None else [0.0, 0.0], score=1.0 if xy is not None else 0.0)
    return dict(box_xyxy=box, lower=lower, xy=[], scores=[])


def run_window(byi_det, byi_leg, order, k0, k, f0, preds0, preds_k):
    """Track bodies + legs from keyframe k0 to keyframe k; return synthetic [instA, instB]."""
    pair = T.click_pair(f0, preds0)
    tracks = T.init_tracks(f0, preds0, byi_det[k0]['people'])
    slots = {}
    for aid in 'AB':
        if pair[aid] is not None:
            l1, l2 = legs_of(preds0[pair[aid]]['lower']); slots[aid + '1'], slots[aid + '2'] = l1, l2
    def anchors_scale(tr, frame_legs):
        anc, diags = {}, []
        for aid in 'AB':
            t = tr.get(aid)
            if not t: continue
            diags.append(ev.diag(t['box']))
            j = next((i for i, p in enumerate(byi_det[frame_legs]['people']) if p['box'] == t['box']), None) if frame_legs in byi_det else None
            legs = byi_leg.get(frame_legs, {}).get('legs') if frame_legs in byi_leg else None
            anc[aid] = hip_centre(legs_of(legs[j])) if (j is not None and legs and j < len(legs)) else None
        return anc, (sum(diags) / len(diags) if diags else 300.0)
    for idx in order:
        if not (k0 < idx < k): continue
        tracks = T.step(tracks, byi_det[idx]['people'])
        legs = byi_leg.get(idx, {}).get('legs') or []
        cands = [l for d in legs for l in legs_of(d)]
        anc, scale = anchors_scale(tracks, idx)
        slots = update(slots, assign(slots, cands, anc, scale), cands)
    if k in byi_det: tracks = T.step(tracks, byi_det[k]['people'])
    anc, scale = anchors_scale(tracks, k)
    cands = [l for p in preds_k for l in legs_of(p['lower'])]
    pick = assign(slots, cands, anc, scale)
    final = {s: cands[j] for s, j in pick.items()}
    boxes = {aid: (tracks[aid]['box'] if tracks.get(aid) else [0, 0, 1, 1]) for aid in 'AB'}
    return [to_instance(final, 'A', boxes['A']), to_instance(final, 'B', boxes['B'])]


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ann = e8.load_slot(BF.MERGED, 1); res = collections.defaultdict(list); per_group = {}
    with e9.with_hips():
        for lp in sorted(RTMW.glob('G*.json')):
            g = json.loads(lp.read_text(encoding='utf-8'))['group']
            dd = json.loads((T.DENSE/f'{g}.json').read_text(encoding='utf-8'))
            byi_leg = {f['frame']: f for f in json.loads(lp.read_text(encoding='utf-8'))['frames']}
            fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
            pred = {f['source_frame_index']: f['people'] for f in e9.add_hips(json.loads((T.D/'eval_inference_v77/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')))['frames']}
            byi = {f['frame']: f for f in dd['frames']}; order = sorted(byi); keys = [k for k in dd['annotated'] if k in byi]
            for n, k in enumerate(keys):
                if n == 0: continue
                f = fr[k]; boxes = {a['athlete_id']: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for a in f['athletes']}
                res['gt_box_iou'] += [dict(r, group=g) for r in T.score_link(f, pred[k], ev.match_athletes(boxes, pred[k]))]
                res['oracle'] += [dict(r, group=g) for r in T.score_link(f, pred[k], T.oracle_pair(f, pred[k]))]
                t = T.run_track(byi, order, keys[n - 1], k, fr[keys[n - 1]], pred[keys[n - 1]])
                res['reinit'] += [dict(r, group=g) for r in T.score_link(f, pred[k], T.link_from_tracks(t, pred[k]))]
                syn = run_window(byi, byi_leg, order, keys[n - 1], k, fr[keys[n - 1]], pred[keys[n - 1]], pred[k])
                res['legs'] += [dict(r, group=g) for r in T.score_link(f, syn, {'A': 0, 'B': 1})]
            per_group[g] = {v: T.tally([r for r in res[v] if r['group'] == g]) for v in res}
    out = dict(protocol='v88 merged annotations, @0.05, hips+knees+ankles; eval keyframes exclude each group\'s first; '
               f'LAMBDA={LAMBDA}, GATE={GATE}, SMIN={SMIN} (not tuned)', groups=len(per_group),
               variants={v: T.tally(rows) | dict(group_ci=T.boot(rows)) for v, rows in res.items()},
               by_occlusion={v: {lv: T.tally([r for r in rows if r['occlusion'] == lv]) for lv in ('L0', 'L1', 'L2')} for v, rows in res.items()},
               per_group=per_group)
    (T.OUT/'legs_results.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    names = dict(T.NAMES, legs='다리 단위 재배정(직전 키프레임에서 지정)')
    L = ['# v90 다리 단위 재배정 실험 (RTMW, @0.05)', '', out['protocol'], f"그룹 {out['groups']}개", '',
         '| 방법 | 판정 관절 | 정확도 (95% CI) | 상대 혼입 | 위치 이탈 | 누락 |', '| --- | ---: | --- | ---: | ---: | ---: |']
    for v in ('gt_box_iou', 'reinit', 'legs', 'oracle'):
        x = out['variants'][v]; ci = x['group_ci']
        L.append(f"| {names[v]} | {x['n']} | {x['rate']:.3f} ({ci['lo']:.3f}–{ci['hi']:.3f}) | {x['opponent_swap']} | {x['position_drift']} | {x['missing']} |")
    L += ['', '가림별 정확도 (L0 / L1 / L2):']
    for v in ('gt_box_iou', 'reinit', 'legs', 'oracle'):
        b = out['by_occlusion'][v]; L.append(f"- {names[v]}: " + ' / '.join(f"{b[l]['rate']:.3f}" if b[l]['rate'] is not None else '—' for l in ('L0', 'L1', 'L2')))
    (T.OUT/'legs_results.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
