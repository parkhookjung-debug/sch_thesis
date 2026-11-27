"""v118 one-time scoring (.venv; plan docs/followup15_plan_v118.md). Same scoring code and defaults as the paper (eval_v79.evaluate,
IoU linking, score >= 0.3, 0.05*s) on the 38 groups. new = vitpose_b_v118 (followup15_v118/inference), base = stored v108 ViTPose-B
(eval_v98_merged/v99_38g/inference/vitpose_b, same RTMO-L boxes). Primary: opponent-swap rate difference new - base, group-paired
bootstrap 1,000 (seed 118). Pass = swap CI upper < 0 and accuracy-difference CI lower > -0.02. Output followup15_v118/score.json"""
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
from score import summ

D = HERE.parent.parent.parent/'data/derived/two_athlete'; B = D/'eval_v98_merged/v99_38g'; OUT = D/'followup15_v118'
MODELS = {'base': B/'inference/vitpose_b', 'new': OUT/'inference/vitpose_b_v118'}


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    if (OUT/'score.json').exists(): raise SystemExit('already scored once; not re-run')
    meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(B/'annotations', 1).items() if g in meta}
    assert not any(g in {f'G{i}' for i in range(81, 200)} for g in ann)
    preds = {m: {g: json.loads((p/f'{g}.json').read_text(encoding='utf-8')) for g in ann} for m, p in MODELS.items()}
    ev.SCORE_MIN = 0.3; rows = {m: e9.evaluate(ann, preds[m], meta, 0.05) for m in MODELS}
    S = {m: summ(r) for m, r in rows.items()}
    pg = {m: collections.defaultdict(collections.Counter) for m in MODELS}
    for m, rr in rows.items():
        for r in rr:
            if r['outcome'] == 'undecidable': continue
            c = pg[m][r['group']]; c['n'] += 1; c['correct'] += r['outcome'] == 'correct'; c['swap'] += r['outcome'] == 'opponent_swap'
            c['j_' + r['joint_type'] + '_n'] += 1; c['j_' + r['joint_type'] + '_swap'] += r['outcome'] == 'opponent_swap'
    gs = sorted(ann); rate = lambda m, smp, k: sum(pg[m][g][k] for g in smp) / max(1, sum(pg[m][g]['n'] for g in smp))
    rng = random.Random(118); dsw, dac = [], []
    for _ in range(1000):
        smp = [rng.choice(gs) for _ in gs]; dsw.append(rate('new', smp, 'swap') - rate('base', smp, 'swap')); dac.append(rate('new', smp, 'correct') - rate('base', smp, 'correct'))
    dsw.sort(); dac.sort()
    comp = dict(swap_diff=rate('new', gs, 'swap') - rate('base', gs, 'swap'), swap_ci=[dsw[25], dsw[974]],
                acc_diff=rate('new', gs, 'correct') - rate('base', gs, 'correct'), acc_ci=[dac[25], dac[974]])
    comp['pass'] = comp['swap_ci'][1] < 0 and comp['acc_ci'][0] > -0.02
    joints = {m: {j: sum(pg[m][g][f'j_{j}_swap'] for g in gs) / max(1, sum(pg[m][g][f'j_{j}_n'] for g in gs)) for j in ('hip', 'knee', 'ankle')} for m in MODELS}
    out = dict(summary=S, comparison=comp, swap_by_joint=joints, groups=len(gs), n_boot=1000, seed=118)
    (OUT/'score.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    for m in S: print(m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in S[m].items() if k != 'occ'}, {l: (round(o['acc'], 3), round(o['swap'], 3)) for l, o in S[m]['occ'].items()})
    print(json.dumps(comp, indent=1)); print(joints)


if __name__ == '__main__':
    main()
