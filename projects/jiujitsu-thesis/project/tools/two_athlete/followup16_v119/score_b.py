"""v119 stage B scoring (.venv; plan docs/followup16_plan_v119.md + addendum 1). Paper scoring (eval_v79.evaluate, 0.05*s, IoU linking) on the 38 groups.
Main set = joints NOT clicked in J2 (same joints in every condition; clicked GT joints removed). Difference J2 - J0, group-paired bootstrap 1,000 (seed 119).
Gate to stage C: swap difference < 0 and accuracy difference > -0.02 on the unclicked joints (point estimates). Output followup16_v119/score_b.json"""
import collections
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent/'models_v108'))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9

D = HERE.parent.parent.parent/'data/derived/two_athlete'; B = D/'eval_v98_merged/v99_38g'; OUT = D/'followup16_v119'; REF = D/'models_v109/inference/sam3d_det'
PRE = sys.argv[1] if len(sys.argv) > 1 else ''   # '' = SAM 3D Body, 'cp_' = Click-Pose
CONDS = tuple(PRE + c for c in ('J0', 'J1', 'J2', 'J2over'))


def load(c, ann):
    out = {}
    for g in ann:
        have = {f['source_frame_index']: f for f in json.loads((OUT/'inference'/c/f'{g}.json').read_text(encoding='utf-8'))['frames']} if (OUT/'inference'/c/f'{g}.json').exists() else {}
        ref = json.loads((REF/f'{g}.json').read_text(encoding='utf-8'))
        out[g] = dict(ref, frames=[have.get(f['source_frame_index'], dict(source_frame_index=f['source_frame_index'], people=[])) for f in ref['frames']])
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(B/'annotations', 1).items() if g in meta}
    assert not any(g in {f'G{i}' for i in range(81, 200)} for g in ann)
    ev.SCORE_MIN = 0.3; clicks = json.loads((OUT/('clicks_cp.json' if PRE else 'clicks_b.json')).read_text(encoding='utf-8'))
    key = lambda r: (r['group'], r['source_frame_index'], r['athlete'], r['joint'])
    R = {c: {key(r): r for r in e9.evaluate(ann, load(c, ann), meta, 0.05) if r['outcome'] != 'undecidable'} for c in CONDS}
    keys = set(R[PRE + 'J0']); assert all(set(R[c]) == keys for c in CONDS)
    clicked = {k for k in keys if k[3] in clicks.get(k[0], {}).get(str(k[1]), {}).get(k[2], [])}; un = sorted(keys - clicked); cl = sorted(clicked)
    summ = lambda c, ks: dict(n=len(ks), **{o: sum(R[c][k]['outcome'] == o for k in ks) for o in ('correct', 'opponent_swap', 'position_drift', 'missing')})
    res = dict(all={c: summ(c, sorted(keys)) for c in CONDS}, unclicked={c: summ(c, un) for c in CONDS}, clicked={c: summ(c, cl) for c in CONDS})
    tr = collections.Counter((R[PRE + 'J0'][k]['outcome'], R[PRE + 'J2'][k]['outcome']) for k in un); res['transitions_unclicked_J0_to_J2'] = {f'{a}->{b}': v for (a, b), v in tr.items() if a != b}
    gs = sorted({k[0] for k in un}); per = {c: collections.defaultdict(collections.Counter) for c in CONDS}
    for c in per:
        for k in un:
            p = per[c][k[0]]; p['n'] += 1; p['correct'] += R[c][k]['outcome'] == 'correct'; p['swap'] += R[c][k]['outcome'] == 'opponent_swap'
    rate = lambda c, smp, f: sum(per[c][g][f] for g in smp) / max(1, sum(per[c][g]['n'] for g in smp))
    comp = {}
    for c in (PRE + 'J1', PRE + 'J2'):
        rng = random.Random(119); ds, da = [], []
        for _ in range(1000):
            smp = [rng.choice(gs) for _ in gs]; ds.append(rate(c, smp, 'swap') - rate(PRE + 'J0', smp, 'swap')); da.append(rate(c, smp, 'correct') - rate(PRE + 'J0', smp, 'correct'))
        ds.sort(); da.sort()
        comp[c] = dict(swap_diff=rate(c, gs, 'swap') - rate(PRE + 'J0', gs, 'swap'), swap_ci=[ds[25], ds[974]], acc_diff=rate(c, gs, 'correct') - rate(PRE + 'J0', gs, 'correct'), acc_ci=[da[25], da[974]])
    res['unclicked_vs_J0'] = comp; res['gate_to_stage_c'] = comp[PRE + 'J2']['swap_diff'] < 0 and comp[PRE + 'J2']['acc_diff'] > -0.02; res['groups'] = len(gs); res['n_clicked_joints'] = len(cl)
    (OUT/f'score_b{PRE}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8'); print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
