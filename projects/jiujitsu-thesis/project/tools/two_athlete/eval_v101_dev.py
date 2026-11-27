"""v101 follow-up (DEVELOPMENT ONLY: YouTube 25 groups of the 28-group set; G71-G80 not read).
Targets the v100 failure cause (tracker drifting to a third person): appearance re-ID (v100, W=1) + a hard appearance gate -
a detection whose torso colour histogram differs from the athlete template by Bhattacharyya distance > TAU cannot take that
athlete's track (the track coasts instead). TAU grid {off, 0.35, 0.45, 0.55}. Also writes the tracked athlete boxes at every
evaluated keyframe (best setting) for the tracker-box SAM 2 variant (eval_v101_trackmask.py).
Output: data/derived/two_athlete/followup3_v101/{dev_gate.json, track_boxes_dev.json}"""
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v100_dev_identity as I

ROOT = HERE.parent.parent
D = ROOT/'data/derived/two_athlete'
F = D/'followup3_v101'
W = 1.0
TAUS = (None, 0.35, 0.45, 0.55)


def make_step(T, ev, W, tau, lookup, templates):
    def cost(aid, t, det):
        c = T.cost(t, det)
        b = I.bhatt(templates.get(aid), lookup(det)) if templates.get(aid) is not None else 0.0
        if tau is not None and lookup(det) is not None and b > tau: return 99.0          # appearance gate: not this athlete
        return c + W * b
    def step(tracks, people):
        best, bc = {}, float('inf'); opts = [None] + list(range(len(people)))
        for i, j in itertools.product(opts, opts):
            if i is not None and i == j: continue
            pair = {'A': i, 'B': j}; c = 0.0
            for aid, k in pair.items():
                if tracks.get(aid) is None: c += 0 if k is None else 5; continue
                c += T.GATE if k is None else cost(aid, tracks[aid], people[k])
            if c < bc: best, bc = pair, c
        new = {}
        for aid, k in best.items():
            if k is not None and tracks.get(aid) is not None and cost(aid, tracks[aid], people[k]) <= T.GATE + W: new[aid] = dict(people[k], coast=0)
            else: new[aid] = dict(tracks[aid], coast=tracks[aid].get('coast', 0) + 1) if tracks.get(aid) else None
        boxes = {a: (new[a]['box'] if new.get(a) and new[a].get('coast', 1) == 0 else None) for a in 'AB'}
        clean = not (boxes['A'] and boxes['B'] and ev.iou(boxes['A'], boxes['B']) >= I.CLEAN_IOU)
        for a in 'AB':
            if not boxes[a]: continue
            f = lookup(new[a])
            if f is None: continue
            if a not in templates: templates[a] = np.asarray(f)
            elif clean: templates[a] = (1 - I.EMA) * templates[a] + I.EMA * np.asarray(f)
        return new
    return step


def main():
    import csv
    import eval_v77 as ev, eval_v79 as e9, track_link_v90 as T, eval_v97_candidates as C
    sys.stdout.reconfigure(encoding='utf-8'); F.mkdir(parents=True, exist_ok=True)
    meta, ann, preds, cfg = C.load('dev')
    cats = {}
    with (D/'link_diag_v90/rows.csv').open(encoding='utf-8') as fh:
        for r in csv.DictReader(fh): cats[(r['group'], int(r['frame']), r['athlete'])] = r['category']
    feats = {g: {int(k): v for k, v in json.loads((I.APP/f'{g}.json').read_text(encoding='utf-8')).items()} for g in cfg['groups']}
    orig = T.step; res, rows_by, boxes_by = {}, {}, {}
    for tau in TAUS:
        out_l, out_t, bx = {}, {}, {}
        for g in cfg['groups']:
            dd = {f['frame']: f for f in json.loads((cfg['dense']/f'{g}.json').read_text(encoding='utf-8'))['frames']}
            box2f = {tuple(round(v, 2) for v in p['box']): h for idx, fr_ in dd.items() for p, h in zip(fr_['people'], feats[g].get(idx, []))}
            lookup = lambda det, m=box2f: m.get(tuple(round(v, 2) for v in det['box'])) if det else None
            T.step = make_step(T, ev, W, tau, lookup, {})
            try:
                with e9.with_hips():
                    fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
                    pred = {i: preds[('rtmo_rtmw', gg, i)] for (m, gg, i) in preds if m == 'rtmo_rtmw' and gg == g}
                    once, *_ = C.run_once(g, fr, pred, cfg)
                    for k, o in once.items():
                        out_l[(g, k)] = (o['legs'], {'A': 0, 'B': 1}); out_t[(g, k)] = (pred[k], o['link']); bx[f'{g}|{k}'] = o['boxes']
            finally:
                T.step = orig
        tag = 'off' if tau is None else str(tau)
        for name, o in ((f'①L tau={tag}', out_l), (f'①T tau={tag}', out_t)):
            rows, kn, okk = C.score_method(ann, o, cats); rows_by[name] = rows; res[name] = C.summary(rows, kn, okk)
        boxes_by[tag] = bx
    out_b = {}
    with e9.with_hips():
        for (g, k) in out_l:
            f = next(x for x in ann[g]['frames'] if x['source_frame_index'] == k); P = preds[('rtmo_rtmw', g, k)]
            out_b[(g, k)] = (P, ev.match_athletes(C.boxes_of(f), P))
    rows, kn, okk = C.score_method(ann, out_b, cats); rows_by['B0'] = rows; res['B0'] = C.summary(rows, kn, okk)
    for n in res:
        res[n]['vs_B0'] = C.paired_boot(rows_by[n], rows_by['B0'])
        res[n]['vs_tau_off'] = C.paired_boot(rows_by[n], rows_by[n.split('tau=')[0] + 'tau=off']) if 'tau=' in n else None
    best = max((n for n in res if n.startswith('①L')), key=lambda n: res[n]['accuracy'])
    (F/'dev_gate.json').write_text(json.dumps(dict(results=res, best=best, W=W), ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    (F/'track_boxes_dev.json').write_text(json.dumps(dict(setting=best, boxes=boxes_by[best.split('tau=')[1]]), ensure_ascii=False), encoding='utf-8')
    for n, s in res.items():
        print(f"{n:16s} acc={s['accuracy']:.3f} opp={s['opponent']} miss={s['missing']} drift={s['drift']} vsB0={[round(x*100,1) for x in s['vs_B0']['acc_diff']]}"
              + (f" vsOff={[round(x*100,1) for x in s['vs_tau_off']['acc_diff']]}" if s.get('vs_tau_off') else ''))
    print('best', best)


if __name__ == '__main__':
    main()
