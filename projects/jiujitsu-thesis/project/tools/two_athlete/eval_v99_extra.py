"""v99 (.venv): extra analyses on the 38-group merge (eval_v98_merged/v99_38g) — same methods as for the 28-group set:
  1) EDA (eda_v98 with its inputs pointed at the merge)            -> data/derived/two_athlete/eda_v99/
  2) OKS/AP + hidden swaps (eval_v91_oks functions)                -> eval_v98_merged/v99_38g/results/oks.json
  3) cause regression (why_hard_v98 method; hold-out = own scene indicator) -> .../results/why_hard.json
  4) live x leg-entanglement (frame position label) breakdown, 28 vs 38 groups -> .../results/live_entanglement.json
Nothing existing is overwritten."""
import collections
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import eval_v91_oks as O
import why_hard_v98 as WH
import eda_v98 as EDA

D = HERE.parent.parent/'data/derived/two_athlete'
TAG = sys.argv[1] if len(sys.argv) > 1 else 'v99_38g'
B = D/'eval_v98_merged'/TAG
RES = B/'results'
MODELS = ['rtmo_rtmw', 'vitpose_b', 'pmpose_s', 'rtmo_l', 'bmp_v2', 'rtmo_dwpose', 'yolo11x_pose']
ENT = {'ashi_garami', 'outside_ashi', 'saddle', 'fifty_fifty', 'other_entanglement'}


def load():
    meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = e8.load_slot(B/'annotations', 1)
    return meta, ann


def preds_of(m, ann):
    return {g: json.loads((B/'inference'/m/f'{g}.json').read_text(encoding='utf-8')) for g in ann}


def eda():
    EDA.OUT = D/'eda_v99'; EDA.ANN_ROOT = B/'annotations'; EDA.META_PATH = B/'group_meta.json'
    EDA.PK_EXTRA = [D/'holdout_v96/packets']; EDA.TIME_STORES = [EDA.POINTS, EDA.ROOT/'data/annotations/holdout_v96']
    EDA.CONDS = ['leg_entanglement', 'comparison', 'vicos_live_sparring', 'holdout_live']
    EDA.main()


def oks(meta, ann):
    frames = {(g, f['source_frame_index']): O.gt_instances(f) for g, r in ann.items() for f in r['frames']
              if f['review_status'] == 'complete' and f['shot_or_replay_transition'] is not True}
    frames = {k: v for k, v in frames.items() if v}
    res = {}
    with e9.with_hips():
        for m in MODELS:
            preds = {}
            for g, doc in preds_of(m, ann).items():
                for f in e9.add_hips(doc)['frames']: preds[(g, f['source_frame_index'])] = f['people']
            res[m] = {f'area{sc}': O.evaluate_ap(frames, preds, sc) | dict(hidden=O.hidden_swaps(ann, preds, meta, sc)) for sc in (1.0, 0.5)}
    return res


def regression_rows(meta, ann):
    preds = preds_of('rtmo_rtmw', ann)
    rs = [r for r in e9.evaluate(ann, preds, meta, 0.05) if r['outcome'] != 'undecidable']
    fr = {}
    for g, r in ann.items():
        man = {im['source_frame_index']: im for im in json.loads((EDA.pk(g)/'manifest.json').read_text(encoding='utf-8'))['images']}
        for f in r['frames']:
            if f['review_status'] != 'complete': continue
            im = man[f['source_frame_index']]; idiag = math.hypot(im['width'], im['height'])
            A = {a['athlete_id']: a for a in f['athletes']}
            bx = {k: (a['body_box'] if a['identity_visibility'] == 'identifiable' and a['body_box'] else None) for k, a in A.items()}
            fr[(g, f['source_frame_index'])] = dict(iou=ev.iou(bx['A'], bx['B']) if bx['A'] and bx['B'] else 0.0, size={k: (ev.diag(v) / idiag if v else None) for k, v in bx.items()})
    out = []
    for r in rs:
        m = meta[r['group']]; f = fr[(r['group'], r['source_frame_index'])]
        out.append(dict(group=r['group'], y=int(r['outcome'] == 'correct'), swap=int(r['outcome'] == 'opponent_swap'), occ=r['occlusion'], live=int(m['activity'] == 'live'),
                        scene=m['condition'], size=f['size'][r['athlete']], iou=f['iou'], jt=r['joint_type'], ent=int(r['position_name'] in ENT),
                        gi=(1 if m['attire'] == 'gi' else 0 if m['attire'] == 'no_gi' else None), attire=m['attire']))
    return out


def design(R, terms, zs):
    X, names = WH.design(R, [t for t in terms if t != 'ent'], zs)
    cols = [X[:, j] for j in range(X.shape[1])]
    if 'scene' in terms:
        cols.append(np.array([r['scene'] == 'holdout_live' for r in R], float)); names.append('홀드아웃 실전(대 비교군)')
    if 'ent' in terms:
        cols.append(np.array([r['ent'] for r in R], float)); names.append('프레임 자세: 다리 얽힘(대 아님)')
    return np.column_stack(cols), names


def regression(R):
    WH.design_orig = WH.design
    models = [('M0 장면만', ['scene']), ('M3 + 가림·실전·크기·겹침·관절 종류', ['scene', 'occ', 'live', 'size', 'iou', 'jt']),
              ('M5 = M3 + 프레임 자세(다리 얽힘)', ['scene', 'occ', 'live', 'size', 'iou', 'jt', 'ent'])]
    zs = {k: (float(np.mean([r[k] for r in R])), float(np.std([r[k] for r in R]))) for k in ('size', 'iou')}
    out = {}
    for oc in ('y', 'swap'):
        for name, terms in models:
            X, names = design(R, terms, zs); y = np.array([r[oc] for r in R], float); groups = [r['group'] for r in R]
            b = WH.fit(X, y); se = WH.cluster_se(X, y, b, groups)
            by = collections.defaultdict(list)
            for i, g in enumerate(groups): by[g].append(i)
            gs = sorted(by); rng = random.Random(99); boots = []
            for _ in range(WH.N_BOOT):
                idx = np.array([i for g in (rng.choice(gs) for _ in gs) for i in by[g]])
                if np.linalg.matrix_rank(X[idx]) < X.shape[1]: continue
                try: boots.append(WH.fit(X[idx], y[idx]))
                except np.linalg.LinAlgError: continue
            boots = np.array(boots)
            out[f'{oc}|{name}'] = dict(n=len(R), groups=len(gs), boot_ok=len(boots), terms={
                n: dict(OR=float(math.exp(bb)), OR_ci_boot=[float(math.exp(np.quantile(boots[:, j], .025))), float(math.exp(np.quantile(boots[:, j], .975)))],
                        OR_ci_cluster=[float(math.exp(bb - 1.96 * s)), float(math.exp(bb + 1.96 * s))])
                for j, (n, bb, s) in enumerate(zip(names, b, se)) if n != '절편'})
    return out


def live_ent(R, groups_subset):
    def acc(sel):
        rr = [r for r in R if r['group'] in groups_subset and sel(r)]
        if not rr: return None
        by = collections.defaultdict(list)
        for r in rr: by[r['group']].append(r['y'])
        gs = sorted(by); rng = random.Random(0); bs = []
        for _ in range(2000):
            s = [x for g in (rng.choice(gs) for _ in gs) for x in by[g]]; bs.append(sum(s) / len(s))
        bs.sort()
        return dict(joints=len(rr), groups=len(gs), accuracy=float(np.mean([r['y'] for r in rr])), ci=[bs[50], bs[1949]] if len(gs) >= 3 else None,
                    opponent_rate=float(np.mean([r['swap'] for r in rr])))
    return {'실전·다리 얽힘 프레임': acc(lambda r: r['live'] and r['ent']), '실전·얽힘 아님': acc(lambda r: r['live'] and not r['ent']),
            '시연·다리 얽힘 프레임': acc(lambda r: not r['live'] and r['ent']), '시연·얽힘 아님': acc(lambda r: not r['live'] and not r['ent'])}


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    meta, ann = load()
    eda()
    o = oks(meta, ann); (RES/'oks.json').write_text(json.dumps(o, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    R = regression_rows(meta, ann)
    (RES/'why_hard.json').write_text(json.dumps(regression(R), ensure_ascii=False, indent=1), encoding='utf-8')
    g28 = {g for g in ann if not ('G71' <= g <= 'G80' and len(g) == 3)}
    le = {'28그룹': live_ent(R, g28), '38그룹': live_ent(R, set(ann))}
    (RES/'live_entanglement.json').write_text(json.dumps(le, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(le, ensure_ascii=False, indent=1))
    for m in MODELS: print(m, round(o[m]['area1.0']['AP'], 3), {t: (h['athletes'], h['athletes_with_swap']) for t, h in o[m]['area1.0']['hidden'].items()})


if __name__ == '__main__':
    main()
