"""v102 combination candidate M102c (.venv, EXPLORATORY, development data only; rule frozen in docs/followup4_combo_protocol_v102.md
before any result): M101 tracking cost + Wd * (1 - IoU(candidate box, the athlete's DAM4SAM mask box at that dense frame)).
Empty DAM mask -> no term. Gate GATE + W + P + Wd. Wd in {0.5, 1.0}, chosen by mean(①L accuracy on dev 25 groups, G71-G80);
Harmony4D only checked. G81-G88 never read. Output: followup4_v102/combo.json"""
import collections
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v100_dev_identity as I
import eval_v101_method as M
import eval_v102_score as S

F4 = M.D/'followup4_v102'
W, P = 1.0, 0.5


def make_step_d(T, ev, Wd, lookup, templates, dam_of):
    import itertools
    def far(cand, other_box, own_box):
        if other_box is None: return False
        if ev.iou(cand['box'], other_box) > 0: f = False
        else:
            cx = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            f = ev.dist(cx(cand['box']), cx(other_box)) > M.NEAR * (ev.diag(cand['box']) + ev.diag(other_box)) / 2
        return f or (own_box is not None and ev.diag(cand['box']) < M.SMALL * ev.diag(own_box))
    def cost(aid, t, det, other):
        c = T.cost(t, det)
        if templates.get(aid) is not None: c += W * I.bhatt(templates.get(aid), lookup(det))
        if far(det, other['box'] if other else None, t['box']): c += P
        db = dam_of(aid, det)
        if Wd and db is not None: c += Wd * (1 - ev.iou(det['box'], db))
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
            if k is not None and tracks.get(aid) is not None and cost(aid, tracks[aid], people[k], o) <= T.GATE + W + P + Wd: new[aid] = dict(people[k], coast=0)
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


def run(ds, Wd, data):
    import eval_v77 as ev, eval_v79 as e9, track_link_v90 as T, eval_v97_candidates as C
    ann, rt, cfg, cats, appdir = data
    orig = T.step; out_l, out_b = {}, {}; ident = collections.Counter()
    for g in cfg['groups']:
        feats = {int(k): v for k, v in json.loads((appdir/f'{g}.json').read_text(encoding='utf-8')).items()}
        dd = {f['frame']: f for f in json.loads((cfg['dense']/f'{g}.json').read_text(encoding='utf-8'))['frames']}
        box2f = {tuple(round(v, 2) for v in p['box']): h for idx, fr_ in dd.items() for p, h in zip(fr_['people'], feats.get(idx, []))}
        box2i = {tuple(round(v, 2) for v in p['box']): idx for idx, fr_ in dd.items() for p in fr_['people']}
        lookup = lambda det, m=box2f: m.get(tuple(round(v, 2) for v in det['box'])) if det else None
        dam = S.mask_boxes(F4/'dam4sam'/S.SUB[ds], g) or {}
        dam_of = lambda aid, det, dam=dam, box2i=box2i: (dam.get(box2i.get(tuple(round(v, 2) for v in det['box']))) or {}).get(aid)
        T.step = make_step_d(T, ev, Wd, lookup, {}, dam_of)
        try:
            with e9.with_hips():
                fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
                pred = rt(g); once, *_ = C.run_once(g, fr, pred, cfg)
                for k, o in once.items():
                    out_l[(g, k)] = (o['legs'], {'A': 0, 'B': 1}); out_b[(g, k)] = (pred[k], ev.match_athletes(C.boxes_of(fr[k]), pred[k]))
                    ident.update(S.identity(T, fr[k], pred[k], o['link']))
        finally:
            T.step = orig
    rows, kn, okk = C.score_method(ann, out_l, cats); s = C.summary(rows, kn, okk)
    n = sum(ident.values()); s['identity'] = dict(ident, n=n, third_rate=ident['third'] / n if n else None)
    return s, rows


def main():
    import eval_v97_candidates as C
    sys.stdout.reconfigure(encoding='utf-8')
    data = {ds: M.load(ds) for ds in ('dev', 'holdout', 'harmony')}
    base = {ds: M.run(ds, W, P, data[ds]) for ds in data}            # B0, B1, ①L (= M101)
    out = {'rule': 'docs/followup4_combo_protocol_v102.md', 'results': {}}
    for Wd in (0.5, 1.0):
        out['results'][f'Wd={Wd}'] = {}
        for ds in data:
            s, rows = run(ds, Wd, data[ds])
            s['vs_M101'] = C.paired_boot(rows, base[ds][1]['①L']); s['vs_B1'] = C.paired_boot(rows, base[ds][1]['B1'])
            out['results'][f'Wd={Wd}'][ds] = s
            print(f"Wd={Wd} {ds}: acc={s['accuracy']:.3f} (M101 {base[ds][0]['①L']['accuracy']:.3f}, B1 {base[ds][0]['B1']['accuracy']:.3f}) "
                  f"opp={s['opponent']} miss={s['missing']} third={s['identity']['third']}/{s['identity']['n']} vsM101={s['vs_M101']['acc_diff']}", flush=True)
    sel = {k: np.mean([v['dev']['accuracy'], v['holdout']['accuracy']]) for k, v in out['results'].items()}
    out['selection'] = dict(mean_dev_holdout=sel, chosen=max(sel, key=lambda k: (round(sel[k], 6), -float(k.split('=')[1]))))
    out['baselines'] = {ds: {n: base[ds][0][n] for n in ('B0', 'B1', '①L')} for ds in data}
    (F4/'combo.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding='utf-8'); print('chosen', out['selection'])


if __name__ == '__main__':
    main()
