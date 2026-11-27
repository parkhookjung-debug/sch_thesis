"""v91 sensitivity: does the standard-metric vs ownership-metric disagreement survive other criteria and resampling?
- Criteria grid per model: AP (OKS area x1.0 / x0.5), AP50, AP75; ownership+position @0.05 / @0.10; position-only @0.05.
- Rank agreement: Spearman rho between each standard metric and ownership@0.05 across the 7 models.
- Group bootstrap (1,000 resamples of the 28 source groups, seed 91): for model pairs whose order flips between AP and
  ownership@0.05, how often each order holds under each metric.
Output: data/derived/two_athlete/eval_v91_oks/sensitivity.json + sensitivity.md"""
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
import box_fix_v88 as BF

MAIN = [m for m in O.MODELS if m != 'rtmw_gtbox_v88b']


def spearman(a, b):
    ra = {m: r for r, m in enumerate(sorted(a, key=lambda m: -a[m]))}; rb = {m: r for r, m in enumerate(sorted(b, key=lambda m: -b[m]))}
    n = len(a); return 1 - 6 * sum((ra[m] - rb[m]) ** 2 for m in a) / (n * (n * n - 1))


def main(n_boot=1000):
    sys.stdout.reconfigure(encoding='utf-8')
    D = O.D
    meta = {g: v for g, v in json.loads((D/'segment_selection_v76/group_meta_v82.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(BF.MERGED, 1).items() if any(f['review_status'] == 'complete' for f in r['frames'])}
    frames = {(g, f['source_frame_index']): O.gt_instances(f) for g, r in ann.items() for f in r['frames']
              if f['review_status'] == 'complete' and f['shot_or_replay_transition'] is not True}
    frames = {k: v for k, v in frames.items() if v}
    v88 = json.loads((D/'eval_v88_results/results.json').read_text(encoding='utf-8'))['models']
    preds, rows = {}, {}
    with e9.with_hips():
        for m in MAIN:
            p = {}
            for g in ann:
                for f in e9.add_hips(json.loads((D/O.MODELS[m]/m/f'{g}.json').read_text(encoding='utf-8')))['frames']: p[(g, f['source_frame_index'])] = f['people']
            preds[m] = p
            rows[m] = [r for r in e9.evaluate(ann, {g: {'frames': [dict(source_frame_index=k[1], people=v) for k, v in p.items() if k[0] == g]} for g in ann}, meta, 0.05)
                       if r['outcome'] != 'undecidable']
        grid = {}
        for m in MAIN:
            a1, a5 = O.evaluate_ap(frames, preds[m], 1.0), O.evaluate_ap(frames, preds[m], 0.5)
            grid[m] = dict(AP=a1['AP'], AP_area05=a5['AP'], AP50=a1['AP50'], AP75=a1['AP75'],
                           own05=v88[m]['auto@0.05']['ownership_position_rate'], own10=v88[m]['auto@0.1']['ownership_position_rate'],
                           pos05=v88[m]['auto@0.05']['position_only_rate'])
        rho = {k: spearman({m: grid[m][k] for m in MAIN}, {m: grid[m]['own05'] for m in MAIN}) for k in ('AP', 'AP_area05', 'AP50', 'AP75', 'own10', 'pos05')}
        flips = [(a, b) for a, b in itertools.combinations(MAIN, 2) if (grid[a]['AP'] - grid[b]['AP']) * (grid[a]['own05'] - grid[b]['own05']) < 0]
        groups = sorted({k[0] for k in frames}); rng = random.Random(91)
        tally = {f'{a}>{b}': dict(AP=0, own05=0) for a, b in flips}
        for _ in range(n_boot):
            smp = [rng.choice(groups) for _ in groups]
            fr = {};
            for j, g in enumerate(smp):
                for k, v in frames.items():
                    if k[0] == g: fr[(f'{g}#{j}', k[1])] = v
            ap = {}; own = {}
            for m in set(x for f in flips for x in f):
                pr = {(gk, i): preds[m][(gk.split('#')[0], i)] for gk, i in fr}
                ap[m] = O.evaluate_ap(fr, pr, 1.0)['AP']
                rs = [r for g in smp for r in rows[m] if r['group'] == g]; own[m] = sum(r['outcome'] == 'correct' for r in rs) / len(rs)
            for a, b in flips:
                t = tally[f'{a}>{b}']; t['AP'] += ap[a] > ap[b]; t['own05'] += own[a] > own[b]
    out = dict(grid=grid, spearman_vs_own05=rho, flipped_pairs=[f'{a}>{b}' for a, b in flips],
               bootstrap={k: {kk: vv / n_boot for kk, vv in v.items()} for k, v in tally.items()}, n_boot=n_boot)
    (O.OUT/'sensitivity.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    N = O.NAMES
    L = ['# v91 민감도: 기준을 바꿔도 결론이 같은가', '', '| 모델 | AP | AP(면적×0.5) | AP50 | AP75 | 선수+위치 @0.05 | @0.10 | 위치만 @0.05 |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for m in MAIN:
        g = grid[m]; L.append(f"| {N[m]} | {g['AP']:.3f} | {g['AP_area05']:.3f} | {g['AP50']:.3f} | {g['AP75']:.3f} | {g['own05']:.3f} | {g['own10']:.3f} | {g['pos05']:.3f} |")
    L += ['', '선수+위치 @0.05 순위와의 Spearman ρ (모델 7개): ' + ', '.join(f'{k} {v:.2f}' for k, v in rho.items()), '',
          f'AP와 선수+위치에서 순서가 뒤집힌 모델 쌍 (그룹 bootstrap {n_boot}회, 앞 모델이 더 높게 나온 비율):', '',
          '| 쌍 (A > B) | AP에서 A > B | 선수+위치에서 A > B |', '| --- | ---: | ---: |']
    for k, v in out['bootstrap'].items():
        a, b = k.split('>'); L.append(f"| {N[a]} > {N[b]} | {v['AP']:.0%} | {v['own05']:.0%} |")
    (O.OUT/'sensitivity.md').write_text('\n'.join(L) + '\n', encoding='utf-8'); print('\n'.join(L))


if __name__ == '__main__':
    main()
