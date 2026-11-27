"""v99 (.venv): extra numbers for the slide sheet (docs/slide_numbers_v99.md) on the 38-group merge:
per-scene accuracy (all judged joints / L0 only) incl. comparison demo vs live; Spearman + group-bootstrap flip rates
(AP vs ownership@0.05; same method as eval_v91_sens, 1,000 resamples of the 38 groups, seed 91).
Output: data/derived/two_athlete/eval_v98_merged/v99_38g/results/slide_extra.json"""
import itertools
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v78 as e8
import eval_v79 as e9
import eval_v91_oks as O
import eval_v91_sens as S

B = HERE.parent.parent/'data/derived/two_athlete/eval_v98_merged/v99_38g'
MAIN = ['rtmo_rtmw', 'vitpose_b', 'pmpose_s', 'rtmo_l', 'bmp_v2', 'rtmo_dwpose', 'yolo11x_pose']


def main(n_boot=1000):
    sys.stdout.reconfigure(encoding='utf-8')
    meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = e8.load_slot(B/'annotations', 1)
    frames = {(g, f['source_frame_index']): O.gt_instances(f) for g, r in ann.items() for f in r['frames'] if f['review_status'] == 'complete' and f['shot_or_replay_transition'] is not True}
    frames = {k: v for k, v in frames.items() if v}
    preds, rows = {}, {}
    with e9.with_hips():
        for m in MAIN:
            p = {}
            for g in ann:
                for f in e9.add_hips(json.loads((B/'inference'/m/f'{g}.json').read_text(encoding='utf-8')))['frames']: p[(g, f['source_frame_index'])] = f['people']
            preds[m] = p
            rows[m] = [r for r in e9.evaluate(ann, {g: {'frames': [dict(source_frame_index=k[1], people=v) for k, v in p.items() if k[0] == g]} for g in ann}, meta, 0.05) if r['outcome'] != 'undecidable']
        grid = {m: dict(AP=O.evaluate_ap(frames, preds[m], 1.0)['AP'], own05=sum(r['outcome'] == 'correct' for r in rows[m]) / len(rows[m])) for m in MAIN}
        rho = S.spearman({m: grid[m]['AP'] for m in MAIN}, {m: grid[m]['own05'] for m in MAIN})
        flips = [(a, b) for a, b in itertools.combinations(MAIN, 2) if (grid[a]['AP'] - grid[b]['AP']) * (grid[a]['own05'] - grid[b]['own05']) < 0]
        if ('vitpose_b', 'rtmo_l') not in flips and ('rtmo_l', 'vitpose_b') not in flips: flips.append(('vitpose_b', 'rtmo_l'))
        groups = sorted({k[0] for k in frames}); rng = random.Random(91)
        tally = {f'{a}>{b}': dict(AP=0, own05=0) for a, b in flips}
        for _ in range(n_boot):
            smp = [rng.choice(groups) for _ in groups]; fr = {}
            for j, g in enumerate(smp):
                for k, v in frames.items():
                    if k[0] == g: fr[(f'{g}#{j}', k[1])] = v
            ap, own = {}, {}
            for m in set(x for f in flips for x in f):
                pr = {(gk, i): preds[m][(gk.split('#')[0], i)] for gk, i in fr}
                ap[m] = O.evaluate_ap(fr, pr, 1.0)['AP']
                rs = [r for g in smp for r in rows[m] if r['group'] == g]; own[m] = sum(r['outcome'] == 'correct' for r in rs) / len(rs)
            for a, b in flips:
                t = tally[f'{a}>{b}']; t['AP'] += ap[a] > ap[b]; t['own05'] += own[a] > own[b]
    # per scene
    R = rows['rtmo_rtmw']; scen = {}
    def st(sel):
        rr = [r for r in R if sel(r)]; l0 = [r for r in rr if r['occlusion'] == 'L0']
        return dict(groups=len({r['group'] for r in rr}), joints=len(rr), accuracy=sum(r['outcome'] == 'correct' for r in rr) / len(rr),
                    visible_only_accuracy=sum(r['outcome'] == 'correct' for r in l0) / len(l0) if l0 else None, L2_share=sum(r['occlusion'] == 'L2' for r in rr) / len(rr),
                    opponent_rate=sum(r['outcome'] == 'opponent_swap' for r in rr) / len(rr))
    for name, sel in (('다리 얽힘', lambda r: r['condition'] == 'leg_entanglement'), ('비교군', lambda r: r['condition'] == 'comparison'),
                      ('비교군 시연', lambda r: r['condition'] == 'comparison' and meta[r['group']]['activity'] == 'demo'),
                      ('비교군 실전', lambda r: r['condition'] == 'comparison' and meta[r['group']]['activity'] == 'live'),
                      ('ViCoS', lambda r: r['condition'] == 'vicos_live_sparring'), ('새 실전 10그룹', lambda r: r['condition'] == 'holdout_live'), ('전체', lambda r: True)):
        scen[name] = st(sel)
    out = dict(grid=grid, spearman_AP_vs_own=rho, flips={k: {kk: vv / n_boot for kk, vv in v.items()} for k, v in tally.items()}, scenes=scen)
    (B/'results/slide_extra.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
