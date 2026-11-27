"""v109 scoring (.venv; plan docs/models_plan_v109.md). Same scoring as v108 (eval_v79.evaluate, IoU, 0.3, 0.05*s).
Scores whatever v109 conditions exist (B conditions are skipped if not run). Output: data/derived/two_athlete/models_v109/scores.json"""
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent/'models_v108'))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import eval_v91_oks as O
import score as S8   # summ, per_group, holm

D = HERE.parent.parent.parent/'data/derived/two_athlete'
B = D/'eval_v98_merged/v99_38g'
OUT = D/'models_v109'
NEW = {'bmp_v2_plus': 'rtmo_rtmw', 'sam3d_gt': 'rtmw_gtbox', 'sam3d_det': 'rtmo_rtmw', 'sam3d_bmpmask': 'rtmo_rtmw', 'sam3d_bmpmask_kp': 'rtmo_rtmw'}
SWAP = {'bmp_v2_plus': 'bmp_v2', 'sam3d_bmpmask': 'bmp_v2', 'sam3d_det': 'rtmo_rtmw', 'sam3d_gt': 'rtmw_gtbox'}


def main():
    sys.stdout.reconfigure(encoding='utf-8'); ev.SCORE_MIN = 0.3
    meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(B/'annotations', 1).items() if g in meta}
    have = [m for m in list(NEW) + ['bmp_v2_rerun'] if (OUT/'inference'/m).exists() and len(list((OUT/'inference'/m).glob('*.json'))) == len(ann)]
    rd = lambda root, m, g: json.loads((root/'inference'/m/f'{g}.json').read_text(encoding='utf-8'))
    preds = {m: {g: rd(B, m, g) for g in ann} for m in ('rtmo_rtmw', 'rtmw_gtbox', 'bmp_v2')}
    preds.update({m: {g: rd(OUT, m, g) for g in ann} for m in have})
    for m in have:   # BMP runs have no detector score (stored bmp_v2 uses None -> AP ranks by mean keypoint score); the v109 files wrote 1.0
        if m.startswith('bmp_'):
            for doc in preds[m].values():
                for f in doc['frames']:
                    for q in f['people']: q['detector_score'] = None
    rows = {m: e9.evaluate(ann, p, meta, 0.05) for m, p in preds.items()}
    Sm = {m: S8.summ(r) for m, r in rows.items()}; PG = {m: S8.per_group(r) for m, r in rows.items()}
    gs = sorted(ann); N = 2000; rng = random.Random(109)
    acc = lambda m, smp, k=0: sum(PG[m][g][k] for g in smp) / sum(PG[m][g][1] for g in smp)
    tests = {f'acc|{m}': (NEW[m], m, 0) for m in have if m in NEW}
    tests.update({f'swap|{m}': (m, SWAP[m], 2) for m in have if m in SWAP})   # new - reference (negative = fewer swaps)
    draws = {k: [] for k in tests}
    for _ in range(N):
        smp = [rng.choice(gs) for _ in gs]
        for k, (a, b, i) in tests.items(): draws[k].append(acc(a, smp, i) - acc(b, smp, i))
    comp = {}
    for k, (a, b, i) in tests.items():
        v = sorted(draws[k]); p = min(1.0, 2 * min(sum(x <= 0 for x in v), sum(x >= 0 for x in v)) / N)
        comp[k] = dict(a=a, b=b, diff=acc(a, gs, i) - acc(b, gs, i), lo=v[int(.025 * N)], hi=v[int(.975 * N) - 1], p=p)
    for m, ph in S8.holm({k: c['p'] for k, c in comp.items() if k.startswith('acc|')}).items(): comp[m]['p_holm'] = ph
    with e9.with_hips():
        gt = {(g, f['source_frame_index']): O.gt_instances(f) for g, r in ann.items() for f in r['frames']
              if f['review_status'] == 'complete' and f['shot_or_replay_transition'] is not True}
        gt = {k: v for k, v in gt.items() if v}
        ap = {m: O.evaluate_ap(gt, {(g, f['source_frame_index']): f['people'] for g, doc in preds[m].items() for f in e9.add_hips(doc)['frames']}, 1.0)['AP']
              for m in preds if m not in ('rtmw_gtbox', 'sam3d_gt')}
    out = dict(summary=Sm, comparisons=comp, ap=ap, conditions_run=have, n_boot=N, seed=109)
    (OUT/'scores.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    for m in Sm: print(m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in Sm[m].items() if k != 'occ'}, {l: (round(o['acc'], 3), round(o['swap'], 3)) for l, o in Sm[m]['occ'].items()})
    print('AP', {m: round(v, 3) for m, v in ap.items()})
    for k, c in comp.items(): print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in c.items()})


if __name__ == '__main__':
    main()
