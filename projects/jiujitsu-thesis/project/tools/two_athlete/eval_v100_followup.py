"""v100 follow-up: independent check of correction methods on hold-out G71-G80 (rules: docs/followup2_protocol_v100.md, frozen first).
Actions (each in its venv):
  .venv          prompts            -> followup2_v100/prompts/holdout/<g>.json  (one-time pick at the pick frame = v90 click_pair)
  .venv-tracking sam2 [--box]       -> followup2_v100/sam2_{gate,box}/holdout/<g>/ (v97 eval_v97_sam2 code, paths redirected)
  .venv-topdown  maskinput gate|box -> followup2_v100/maskinput_{gate,box}/holdout/<g>.json (v97 eval_v97_maskinput code)
  .venv          score              -> followup2_v100/score.json (+ printed table)
Nothing outside followup2_v100 is written."""
import collections
import csv
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent.parent
D = ROOT/'data/derived/two_athlete'
F = D/'followup2_v100'
HD = D/'holdout_v96'
LABELS = ROOT/'data/annotations/holdout_v96'
GROUPS = [f'G{i}' for i in range(71, 81)]


def prompts():
    import eval_v78 as e8, eval_v79 as e9, eval_v97_prompts as P
    ann = e8.load_slot(LABELS, 1); (F/'prompts/holdout').mkdir(parents=True, exist_ok=True)
    for g in GROUPS:
        dd = json.loads((HD/'dense'/f'{g}.json').read_text(encoding='utf-8'))
        fr = {f['source_frame_index']: f for f in ann[g]['frames']}
        pred = {f['source_frame_index']: f['people'] for f in e9.add_hips(json.loads((HD/'inference/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')))['frames']}
        frames = sorted(f['frame'] for f in dd['frames']); keys = dd['annotated']
        video = json.loads((HD/'packets'/g/'packet_v79.json').read_text(encoding='utf-8'))['video_path']
        doc = P.make(g, fr[keys[0]], pred[keys[0]], frames, keys, dict(kind='video', path=video))
        (F/'prompts/holdout'/f'{g}.json').write_text(json.dumps(doc), encoding='utf-8'); print(g, len(frames), doc['pick_instances'])


def sam2(box):
    import eval_v97_sam2 as S
    S.D = F
    outdir = F/('sam2_box' if box else 'sam2_gate')/'holdout'
    for pf in sorted((F/'prompts/holdout').glob('*.json')):
        try: S.run_group(pf, outdir, True, box)
        except Exception as e:  # protocol §3: a failed group counts as missing; record it
            (outdir/pf.stem).mkdir(parents=True, exist_ok=True)
            (outdir/pf.stem/'FAILED.txt').write_text(repr(e), encoding='utf-8'); print(pf.stem, 'FAILED', e)


def maskinput(tag):
    import eval_v97_maskinput as MI
    MI.V97 = F; MI.PACKETS['holdout'] = HD/'packets'
    sys.argv = ['x', 'holdout', tag]; MI.main()


# ---------------- scoring ----------------
def score():
    import eval_v77 as ev, eval_v78 as e8, eval_v79 as e9, track_link_v90 as T, track_leg_v90 as L, eval_v97_candidates as C
    import link_diag_v90 as LD
    sys.stdout.reconfigure(encoding='utf-8')
    ann = e8.load_slot(LABELS, 1)
    meta = {g: dict(condition='holdout_live', activity='live') for g in GROUPS}
    roots = {'rtmo_rtmw': HD/'inference/rtmo_rtmw', 'pmpose_s': HD/'inference_v98/pmpose_s', 'bmp_v2': HD/'inference_v98/bmp_v2'}
    preds = {m: {g: {f['source_frame_index']: f['people'] for f in e9.add_hips(json.loads((r/f'{g}.json').read_text(encoding='utf-8')))['frames']} for g in GROUPS} for m, r in roots.items()}
    cfg = dict(dense=HD/'dense', dense_rtmw=HD/'dense_rtmw')
    def mi(tag, g):
        p = F/f'maskinput_{tag}'/'holdout'/f'{g}.json'
        if not p.exists(): return {}
        return {f['source_frame_index']: f['people'] for f in e9.add_hips(json.loads(p.read_text(encoding='utf-8')))['frames']}
    out = collections.defaultdict(dict); cats = {}; diag = {}
    with e9.with_hips():
        for g in GROUPS:
            fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
            pred = preds['rtmo_rtmw'][g]
            once, traj, keys, order, byi, byl = C.run_once(g, fr, pred, cfg)
            masks = {t: mi(t, g) for t in ('gate', 'box')}
            # ②→①: same once-tracking, keyframe candidates replaced by the mask-input instances
            comb = {t: run_once_with(g, fr, pred, cfg, masks[t], C, T, L) for t in ('gate', 'box')}
            for k in keys[1:]:
                key = (g, k); P = pred[k]; f = fr[k]
                base = ev.match_athletes(C.boxes_of(f), P)
                out['B0'][key] = (P, base); out['U'][key] = (P, T.oracle_pair(f, P))
                out['①T'][key] = (P, once[k]['link']); out['①L'][key] = (once[k]['legs'], {'A': 0, 'B': 1})
                zero = [C.legs_instances({}, {'A': [0, 0, 1, 1], 'B': [0, 0, 1, 1]})[0]] * 2
                out['②P'][key] = (masks['gate'].get(k, zero), {'A': 0, 'B': 1}); out['②B'][key] = (masks['box'].get(k, zero), {'A': 0, 'B': 1})
                out['②P→①L'][key] = (comb['gate'].get(k, zero), {'A': 0, 'B': 1}); out['②B→①L'][key] = (comb['box'].get(k, zero), {'A': 0, 'B': 1})
                for m in ('pmpose_s', 'bmp_v2'):
                    Q = preds[m][g][k]
                    out[f'{m}:B0'][key] = (Q, ev.match_athletes(C.boxes_of(f), Q))
                    lk = {}
                    for aid in 'AB':
                        b = once[k]['boxes'][aid]; cand = [(ev.iou(b, q['box_xyxy']), j) for j, q in enumerate(Q)]
                        v, j = max(cand) if cand else (0, None); lk[aid] = j if v >= 0.5 and once[k]['link'].get(aid) is not None else None
                    if lk['A'] is not None and lk['A'] == lk['B']: lk['B'] = None
                    out[f'{m}:①T'][key] = (Q, lk)
                # baseline swap category (v90 link_diag rule, baseline instances only)
                for aid in 'AB':
                    bx = C.boxes_of(f)
                    if bx[aid] is None: continue
                    inst = LD.per_instance(f, P, aid, base); a = inst[base.get(aid)]
                    if a[4] == 0: continue
                    best_k, best = max(((kk, v) for kk, v in inst.items() if kk is not None), key=lambda kv: (kv[1][0], -kv[1][1]), default=(None, None))
                    if a[1] == 0: c = 'ok'
                    elif best is not None and best[1] == 0 and best[0] >= a[0] and best_k != base.get(aid):
                        c = 'relink_fixable_label_swap' if best_k is not None and best_k == base.get('B' if aid == 'A' else 'A') else 'relink_fixable'
                    else: c = 'mixed'
                    cats[(g, k, aid)] = c
            diag[g] = dict(pick=json.loads((F/'prompts/holdout'/f'{g}.json').read_text(encoding='utf-8'))['pick_instances'])
    res = {}
    rows_by = {}
    for name, o in out.items():
        rows, kn, okk = C.score_method(ann, o, cats); rows_by[name] = rows
        res[name] = C.summary(rows, kn, okk)
    base_rows = {'': rows_by['B0'], 'pmpose_s:': rows_by['pmpose_s:B0'], 'bmp_v2:': rows_by['bmp_v2:B0']}
    for name in res:
        pre = name.split(':')[0] + ':' if ':' in name else ''
        rng_rows = rows_by[name]; b = base_rows[pre]
        res[name]['vs_B0'] = paired(rng_rows, b)
    full = json.loads((D/'eval_v98_merged/v99_38g/results/results.json').read_text(encoding='utf-8'))
    res['_note'] = dict(B0_60frames_including_pick=full['models']['rtmo_rtmw']['auto@0.05']['by_condition']['holdout_live']['rate'], frames_scored=len(out['B0']),
                        baseline_swap_categories=dict(collections.Counter(cats.values())), pick=diag)
    res['_per_group'] = {name: {g: dict(correct=sum(r['outcome'] == 'correct' for r in rows if r['group'] == g), n=sum(r['group'] == g for r in rows),
                                          opp=sum(r['outcome'] == 'opponent_swap' for r in rows if r['group'] == g), miss=sum(r['outcome'] == 'missing' for r in rows if r['group'] == g))
                                  for g in GROUPS} for name, rows in rows_by.items()}
    (F/'score.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    for n, s in res.items():
        if n.startswith('_'): continue
        v = s['vs_B0']
        print(f"{n:14s} n={s['n']} acc={s['accuracy']:.3f} opp={s['opponent']} miss={s['missing']} L0/L1/L2={[round(s['by_occ'][l]['accuracy'] or 0, 3) for l in ('L0', 'L1', 'L2')]} "
              f"dAcc={v['acc_diff'][0]*100:+.1f}..{v['acc_diff'][1]*100:+.1f} dOpp={v['opp_rate_diff'][0]*100:+.1f}..{v['opp_rate_diff'][1]*100:+.1f} cat={s['swap_by_cat']}")


def paired(rm, rb, n=1000, seed=100):
    import numpy as np
    def agg(rows):
        by = collections.defaultdict(lambda: [0, 0, 0])
        for r in rows:
            v = by[r['group']]; v[0] += r['outcome'] == 'correct'; v[1] += r['outcome'] == 'opponent_swap'; v[2] += 1
        return by
    A, B = agg(rm), agg(rb); gs = sorted(set(A) | set(B)); rng = random.Random(seed); da, do = [], []
    for _ in range(n):
        s = [rng.choice(gs) for _ in gs]
        a = [sum(A[g][i] for g in s) for i in range(3)]; b = [sum(B[g][i] for g in s) for i in range(3)]
        if a[2] and b[2]: da.append(a[0] / a[2] - b[0] / b[2]); do.append(a[1] / a[2] - b[1] / b[2])
    q = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
    return dict(acc_diff=q(da), opp_rate_diff=q(do))


def run_once_with(g, fr, pred, cfg, mi_k, C, T, L):
    """C.run_once with the keyframe candidates replaced by the mask-input instances (protocol §2, ②→①)."""
    if not mi_k: return {}
    pred2 = {k: (mi_k[k] if k in mi_k else v) for k, v in pred.items()}
    k0 = min(fr)
    pred2[k0] = pred[k0]     # the one-time pick stays on the original RTMW instances
    once, *_ = C.run_once(g, fr, pred2, cfg)
    return {k: v['legs'] for k, v in once.items()}


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'prompts': prompts()
    elif a == 'sam2': sam2('--box' in sys.argv)
    elif a == 'maskinput': maskinput(sys.argv[2])
    elif a == 'score': score()
