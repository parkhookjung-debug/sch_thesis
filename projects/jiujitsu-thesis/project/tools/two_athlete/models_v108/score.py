"""v108 scoring (.venv; plan docs/models_plan_v108.md). Same scoring code and defaults as the paper (eval_v79.evaluate,
IoU linking, score >= 0.3, 0.05*s). Output: data/derived/two_athlete/models_v108/{scores.json, tables.md, fig_swap.png}"""
import collections
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import eval_v91_oks as O

D = HERE.parent.parent.parent/'data/derived/two_athlete'
B = D/'eval_v98_merged/v99_38g'
OUT = D/'models_v108'
NEW = ['pmpose_l', 'pmpose_h', 'vitpose_plus_h']
DET = [('rtmo_rtmw', B), ('pmpose_s', B), ('vitpose_b', B), ('pmpose_l', OUT), ('pmpose_h', OUT), ('vitpose_plus_h', OUT)]
GT = [('rtmw_gtbox', B), ('pmpose_s_gtbox', OUT), ('vitpose_b_gtbox', OUT), ('pmpose_l_gtbox', OUT), ('pmpose_h_gtbox', OUT), ('vitpose_plus_h_gtbox', OUT)]
NM = dict(rtmo_rtmw='RTMW', pmpose_s='PMPose-S', vitpose_b='ViTPose-B', pmpose_l='PMPose-L', pmpose_h='PMPose-H', vitpose_plus_h='ViTPose++-H')


def load():
    meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(B/'annotations', 1).items() if g in meta}
    assert not any(g in {f'G{i}' for i in range(81, 200)} for g in ann)
    rd = lambda root, m, g: json.loads(((root/'inference' if root == OUT else root/'inference')/m/f'{g}.json').read_text(encoding='utf-8'))
    preds = {m: {g: rd(root, m, g) for g in ann} for m, root in DET + GT}
    return meta, ann, preds


def summ(rows):
    sc = [r for r in rows if r['outcome'] != 'undecidable']; n = len(sc); c = collections.Counter(r['outcome'] for r in sc)
    occ = {}
    for lv in ('L0', 'L1', 'L2'):
        s = [r for r in sc if r['occlusion'] == lv]
        occ[lv] = dict(n=len(s), acc=sum(r['outcome'] == 'correct' for r in s) / len(s), swap=sum(r['outcome'] == 'opponent_swap' for r in s) / len(s))
    ci = ev.bootstrap(rows)
    return dict(n=n, accuracy=c['correct'] / n, ci=[ci['lo'], ci['hi']], position_only=sum(bool(r['position_hit']) for r in sc) / n,
                swap=c['opponent_swap'] / n, drift=c['position_drift'] / n, missing=c['missing'] / n,
                n_swap=c['opponent_swap'], n_drift=c['position_drift'], n_missing=c['missing'], occ=occ)


def per_group(rows):
    by = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        if r['outcome'] == 'undecidable': continue
        by[r['group']][0] += r['outcome'] == 'correct'; by[r['group']][1] += 1; by[r['group']][2] += r['outcome'] == 'opponent_swap'
    return by


def holm(ps):
    order = sorted(ps, key=ps.get); k = len(order); prev = 0.0; out = {}
    for i, m in enumerate(order):
        prev = min(1.0, max(prev, (k - i) * ps[m])); out[m] = prev
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8'); meta, ann, preds = load(); ev.SCORE_MIN = 0.3
    rows = {m: e9.evaluate(ann, preds[m], meta, 0.05) for m, _ in DET + GT}
    S = {m: summ(r) for m, r in rows.items()}; PG = {m: per_group(r) for m, r in rows.items()}
    gs = sorted(ann); N = 2000
    acc = lambda m, smp, k=0: sum(PG[m][g][k] for g in smp) / sum(PG[m][g][1] for g in smp)
    pairs = {('det', m): ('rtmo_rtmw', m, 0) for m in NEW}
    pairs.update({('gt', m): ('rtmw_gtbox', m + '_gtbox', 0) for m in NEW})
    swaps = {('swap', 'pmpose_l'): ('pmpose_s', 'pmpose_l', 2), ('swap', 'pmpose_h'): ('pmpose_s', 'pmpose_h', 2), ('swap', 'vitpose_plus_h'): ('vitpose_b', 'vitpose_plus_h', 2)}
    rng = random.Random(108); draws = {k: [] for k in list(pairs) + list(swaps)}
    for _ in range(N):
        smp = [rng.choice(gs) for _ in gs]
        for k, (a, b, idx) in list(pairs.items()) + list(swaps.items()): draws[k].append(acc(a, smp, idx) - acc(b, smp, idx))
    comp = {}
    for k, (a, b, idx) in list(pairs.items()) + list(swaps.items()):
        v = sorted(draws[k]); p = min(1.0, 2 * min(sum(x <= 0 for x in v), sum(x >= 0 for x in v)) / N)
        comp['|'.join(k)] = dict(a=a, b=b, diff=acc(a, gs, idx) - acc(b, gs, idx), lo=v[int(.025 * N)], hi=v[int(.975 * N) - 1], p=p)
    for cond in ('det', 'gt'):
        for m, ph in holm({m: comp[f'{cond}|{m}']['p'] for m in NEW}).items(): comp[f'{cond}|{m}']['p_holm'] = ph
    # OKS AP (detected boxes only, as table 8)
    with e9.with_hips():
        gt = {(g, f['source_frame_index']): O.gt_instances(f) for g, r in ann.items() for f in r['frames']
              if f['review_status'] == 'complete' and f['shot_or_replay_transition'] is not True}
        gt = {k: v for k, v in gt.items() if v}
        ap = {m: O.evaluate_ap(gt, {(g, f['source_frame_index']): f['people'] for g, doc in preds[m].items() for f in e9.add_hips(doc)['frames']}, 1.0)['AP'] for m, _ in DET}
    red = {m: 1 - S[m + ('_gtbox' if m != 'rtmo_rtmw' else '')]['n_swap'] / S[m]['n_swap'] if m != 'rtmo_rtmw' else 1 - S['rtmw_gtbox']['n_swap'] / S['rtmo_rtmw']['n_swap'] for m, _ in DET}
    out = dict(summary=S, comparisons=comp, ap=ap, swap_reduction_with_gt_boxes=red, n_boot=N, seed=108)
    (OUT/'scores.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    for m in S: print(m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in S[m].items() if k not in ('occ',)}, {l: (round(o['acc'], 3), round(o['swap'], 3)) for l, o in S[m]['occ'].items()})
    print('AP', {m: round(v, 3) for m, v in ap.items()}); print('GT-box swap reduction', {m: round(v, 3) for m, v in red.items()})
    for k, c in comp.items(): print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in c.items()})


if __name__ == '__main__':
    main()
