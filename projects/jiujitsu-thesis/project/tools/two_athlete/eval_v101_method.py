"""v101 method development (.venv). Development data = YouTube 25 groups (E1 keyframes) + G71-G80 (used once in v100, now development).
Tracker = v90 tracking + v90 leg reassignment (once-mode pick), extended with label-free cues:
  W    : appearance re-ID (torso HSV histogram, Bhattacharyya distance to the athlete template; v100)
  P    : 'two-athlete' cue - a candidate for athlete a gets +P when the other athlete is tracked and the candidate is far from
         it (no box overlap and centre distance > 1.0 x mean box diagonal) or much smaller than a's track (diagonal < 0.6x).
         Grappling athletes stay in contact; referees / spectators / other pairs usually do not.
Grid W in {0, 1} x P in {0, 0.5, 1, 2}; selection = mean of the two development sets' accuracy (①L).
Usage: eval_v101_method.py grid | apply <dataset> <W> <P>   (apply is used for the frozen external tests)
Output: data/derived/two_athlete/followup3_v101/{grid.json, apply_<dataset>.json}"""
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
NEAR, SMALL = 1.0, 0.6
GRID = [(w, p) for w in (0.0, 1.0) for p in (0.0, 0.5, 1.0, 2.0)]


def make_step(T, ev, W, P, lookup, templates):
    def far(cand, other_box, own_box):
        if other_box is None: return False
        if ev.iou(cand['box'], other_box) > 0: f = False
        else:
            cx = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            f = ev.dist(cx(cand['box']), cx(other_box)) > NEAR * (ev.diag(cand['box']) + ev.diag(other_box)) / 2
        small = own_box is not None and ev.diag(cand['box']) < SMALL * ev.diag(own_box)
        return f or small
    def cost(aid, t, det, other):
        c = T.cost(t, det)
        if W and templates.get(aid) is not None: c += W * I.bhatt(templates.get(aid), lookup(det))
        if P and far(det, other['box'] if other else None, t['box']): c += P
        return c
    def step(tracks, people):
        best, bc = {}, float('inf'); opts = [None] + list(range(len(people)))
        for i, j in itertools.product(opts, opts):
            if i is not None and i == j: continue
            pair = {'A': i, 'B': j}; c = 0.0
            for aid, k in pair.items():
                if tracks.get(aid) is None: c += 0 if k is None else 5; continue
                c += T.GATE if k is None else cost(aid, tracks[aid], people[k], tracks.get('B' if aid == 'A' else 'A'))
            if c < bc: best, bc = pair, c
        new = {}
        for aid, k in best.items():
            o = tracks.get('B' if aid == 'A' else 'A')
            if k is not None and tracks.get(aid) is not None and cost(aid, tracks[aid], people[k], o) <= T.GATE + W + P: new[aid] = dict(people[k], coast=0)
            else: new[aid] = dict(tracks[aid], coast=tracks[aid].get('coast', 0) + 1) if tracks.get(aid) else None
        if W:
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


def load(ds):
    import csv
    import eval_v78 as e8, eval_v79 as e9, eval_v97_candidates as C
    if ds == 'dev':
        meta, ann, preds, cfg = C.load('dev'); cats = {}
        with (D/'link_diag_v90/rows.csv').open(encoding='utf-8') as fh:
            for r in csv.DictReader(fh): cats[(r['group'], int(r['frame']), r['athlete'])] = r['category']
        rt = lambda g: {i: preds[('rtmo_rtmw', gg, i)] for (m, gg, i) in preds if m == 'rtmo_rtmw' and gg == g}
        return ann, rt, cfg, cats, I.APP
    if ds == 'holdout':
        H = D/'holdout_v96'; ann = e8.load_slot(ROOT/'data/annotations/holdout_v96', 1)
        groups = [f'G{i}' for i in range(71, 81)]
        rt = lambda g: {f['source_frame_index']: f['people'] for f in e9.add_hips(json.loads((H/'inference/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')))['frames']}
        return ann, rt, dict(dense=H/'dense', dense_rtmw=H/'dense_rtmw', groups=groups), {}, F/'appearance/holdout'
    if ds == 'harmony':
        meta, ann, preds, cfg = C.load('harmony')
        cfg = dict(cfg, groups=[g for g in cfg['groups'] if g.startswith('HGR')])       # grappling sequences only
        rt = lambda g: {i: preds[('rtmo_rtmw', gg, i)] for (m, gg, i) in preds if m == 'rtmo_rtmw' and gg == g}
        return ann, rt, cfg, {}, F/'appearance/harmony'
    raise ValueError(ds)


def run(ds, W, P, data=None):
    import eval_v77 as ev, eval_v79 as e9, track_link_v90 as T, eval_v97_candidates as C
    ann, rt, cfg, cats, appdir = data or load(ds)
    orig = T.step; out_l, out_t, out_b, out_k = {}, {}, {}, {}
    for g in cfg['groups']:
        feats = {int(k): v for k, v in json.loads((appdir/f'{g}.json').read_text(encoding='utf-8')).items()} if W else {}
        dd = {f['frame']: f for f in json.loads((cfg['dense']/f'{g}.json').read_text(encoding='utf-8'))['frames']}
        box2f = {tuple(round(v, 2) for v in p['box']): h for idx, fr_ in dd.items() for p, h in zip(fr_['people'], feats.get(idx, []))}
        lookup = lambda det, m=box2f: m.get(tuple(round(v, 2) for v in det['box'])) if det else None
        T.step = make_step(T, ev, W, P, lookup, {})
        try:
            with e9.with_hips():
                fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
                pred = rt(g); once, *_ = C.run_once(g, fr, pred, cfg)
                for k, o in once.items():
                    out_l[(g, k)] = (o['legs'], {'A': 0, 'B': 1}); out_t[(g, k)] = (pred[k], o['link'])
                    out_b[(g, k)] = (pred[k], ev.match_athletes(C.boxes_of(fr[k]), pred[k]))
                # B1 = deployable baseline without dense video: pick once, then track keyframe-to-keyframe only (v90 'keyonly', original step)
                T.step = orig
                dd2 = {f['frame']: f for f in json.loads((cfg['dense']/f'{g}.json').read_text(encoding='utf-8'))['frames']}
                keys = [k for k in sorted(fr) if k in dd2]
                for n_, k in enumerate(keys[1:], 1):
                    t = T.run_track(dd2, keys, keys[0], k, fr[keys[0]], pred[keys[0]])
                    out_k[(g, k)] = (pred[k], T.link_from_tracks(t, pred[k]))
        finally:
            T.step = orig
    res, rows_by = {}, {}
    for name, o in (('B0', out_b), ('B1', out_k), ('①L', out_l), ('①T', out_t)):
        rows, kn, okk = C.score_method(ann, o, cats); rows_by[name] = rows; res[name] = C.summary(rows, kn, okk)
    for n in ('B1', '①L', '①T'): res[n]['vs_B0'] = C.paired_boot(rows_by[n], rows_by['B0'])
    for n in ('①L', '①T'): res[n]['vs_B1'] = C.paired_boot(rows_by[n], rows_by['B1'])
    return res, rows_by


def grid():
    sys.stdout.reconfigure(encoding='utf-8'); F.mkdir(parents=True, exist_ok=True)
    data = {ds: load(ds) for ds in ('dev', 'holdout')}; out = {}
    for W, P in GRID:
        r = {ds: run(ds, W, P, data[ds])[0] for ds in data}
        out[f'W={W} P={P}'] = r
        print(f"W={W} P={P} | " + ' | '.join(f"{ds}: B0 {r[ds]['B0']['accuracy']:.3f} ①L {r[ds]['①L']['accuracy']:.3f} (opp {r[ds]['①L']['opponent']}, miss {r[ds]['①L']['missing']}) "
                                            f"①T {r[ds]['①T']['accuracy']:.3f}" for ds in r), flush=True)
    best = max(out, key=lambda k: np.mean([out[k][ds]['①L']['accuracy'] for ds in data]))
    (F/'grid.json').write_text(json.dumps(dict(results=out, best=best, rule='max mean(①L accuracy over dev, holdout)'), ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    print('best', best)


def apply(ds, W, P):
    sys.stdout.reconfigure(encoding='utf-8')
    res, rows = run(ds, float(W), float(P))
    (F/f'apply_{ds}.json').write_text(json.dumps(dict(W=W, P=P, results=res), ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    for n, s in res.items():
        print(n, f"acc={s['accuracy']:.3f} KA={s['knee_ankle']['accuracy']:.3f} opp={s['opponent']} miss={s['missing']}", s.get('vs_B0'), s['knee_ankle'])


if __name__ == '__main__':
    if sys.argv[1] == 'grid': grid()
    else: apply(*sys.argv[2:5])
