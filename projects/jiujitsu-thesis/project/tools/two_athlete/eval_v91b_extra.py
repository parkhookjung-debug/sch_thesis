"""v91b extra analyses (no new inference/annotation; v88 merged annotations, RTMW auto @0.05):
(1) occlusion level (L0/L1/L2) x scene (leg entanglement / comparison demo / comparison live / ViCoS live sparring):
    accuracy and opponent-swap rate with joint and group counts, group-bootstrap 95% CI when >= 3 groups.
(2) human baseline for the 2D knee angle: annotator 1 vs annotator 2 on the 35 double-labelled frames
    (A/B mapped by joints as in agreement_v89; sides matched by name, or by the closer pairing if either marks lr_uncertain),
    |difference| median and IQR, next to RTMW's error vs annotator 1 on the same athlete-sides.
Output: data/derived/two_athlete/eval_v91b_extra/results.json + results.md"""
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import eval_v87 as E
import box_fix_v88 as BF
import agreement_v89 as AG

D = E.D
OUT = D/'eval_v91b_extra'
SCENES = (('leg_entanglement', '다리 얽힘'), ('comparison_demo', '비교군 시연'), ('comparison_live', '비교군 실전'), ('vicos_live_sparring', 'ViCoS 실전 스파링'))


def scene(meta_g):
    c = meta_g['condition']
    return f"comparison_{meta_g.get('activity')}" if c == 'comparison' else c


def boot(rows, key, n=2000, seed=91):
    by = {}
    for r in rows: by.setdefault(r['group'], []).append(r)
    gs = sorted(by)
    if len(gs) < 3: return None
    rng = random.Random(seed); v = []
    for _ in range(n):
        s = [x for g in (rng.choice(gs) for _ in gs) for x in by[g]]; v.append(sum(key(x) for x in s) / len(s))
    v.sort(); return [v[int(.025 * n)], v[int(.975 * n) - 1]]


def quart(v):
    v = sorted(v); n = len(v)
    q = lambda p: v[min(n - 1, int(round(p * (n - 1))))]
    return dict(n=n, median=q(.5), q1=q(.25), q3=q(.75)) if v else None


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    meta = {g: v for g, v in json.loads((D/'segment_selection_v76/group_meta_v82.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(BF.MERGED, 1).items() if any(f['review_status'] == 'complete' for f in r['frames'])}
    preds = {g: json.loads((D/'eval_inference_v77/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')) for g in ann}
    with e9.with_hips():
        rows = [r for r in e9.evaluate(ann, preds, meta, 0.05) if r['outcome'] != 'undecidable']
    table = {}
    for sk, _ in SCENES:
        for lv in ('L0', 'L1', 'L2'):
            sub = [r for r in rows if scene(meta[r['group']]) == sk and r['occlusion'] == lv]
            if not sub: continue
            table[f'{sk}|{lv}'] = dict(joints=len(sub), groups=len({r['group'] for r in sub}),
                                      acc=sum(r['outcome'] == 'correct' for r in sub) / len(sub), acc_ci=boot(sub, lambda r: r['outcome'] == 'correct'),
                                      swap=sum(r['outcome'] == 'opponent_swap' for r in sub) / len(sub), swap_ci=boot(sub, lambda r: r['outcome'] == 'opponent_swap'))
    # (2) knee angle human baseline
    r1 = AG.load_store(BF.MERGED, '1'); r2 = AG.load_store(AG.A2, '2')
    sel = {g: set(v) for g, v in json.loads(AG.SEL.read_text(encoding='utf-8'))['frames'].items()}
    kr = {(r['group'], r['source_frame_index'] if 'source_frame_index' in r else None, r['athlete'], r['side']): r
          for r in []}
    with e9.with_hips():
        model_recs = e9.knee_angles(ann, preds, meta)
    # knee_angles records do not carry the frame index; recompute the model angle for the 35 frames directly
    human, model_same = [], []
    for g, rv2 in r2.items():
        f1s = {f['source_frame_index']: f for f in r1[g]['frames']}
        pf = {f['source_frame_index']: f['people'] for f in e9.add_hips(preds[g])['frames']}
        for f2 in rv2['frames']:
            i = f2['source_frame_index']; f1 = f1s.get(i)
            if i not in sel.get(g, ()) or not f1 or f1['review_status'] != 'complete' or f2['review_status'] != 'complete': continue
            m, _ = AG.ab_map(f1, f2)
            a1 = {a['athlete_id']: a for a in f1['athletes']}; a2 = {a['athlete_id']: a for a in f2['athletes']}
            boxes = {x: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for x, a in a1.items()}
            link = ev.match_athletes(boxes, pf[i])
            for aid in 'AB':
                p, q = a1[aid], a2[m[aid]]
                ang = lambda kp, s: e9.angle(*[kp[f'{s}_{j}']['xy'] for j in ('hip', 'knee', 'ankle')]) if all(kp[f'{s}_{j}']['xy'] for j in ('hip', 'knee', 'ankle')) else None
                for side in ('left', 'right'):
                    g1 = ang(p['keypoints'], side)
                    if g1 is None: continue
                    cand = [ang(q['keypoints'], side)]
                    if p['lr_uncertain'] or q['lr_uncertain']: cand.append(ang(q['keypoints'], 'right' if side == 'left' else 'left'))
                    cand = [c for c in cand if c is not None]
                    if cand: human.append(min(abs(g1 - c) for c in cand))
                    k = link.get(aid)
                    if k is not None:
                        lw = pf[i][k]['lower']; pts = [lw[f'{side}_{j}'] for j in ('hip', 'knee', 'ankle')]
                        if all(x['score'] >= ev.SCORE_MIN for x in pts):
                            pa = e9.angle(*[x['xy'] for x in pts])
                            if pa is not None and cand: model_same.append(abs(g1 - pa))
    own = [r['abs_error'] for r in model_recs if r['available'] and not r['opponent_sourced']]
    allm = [r['abs_error'] for r in model_recs if r['available']]
    out = dict(occlusion_by_scene=table, knee_human=quart(human), knee_model_same_sides=quart(model_same),
               knee_model_all=quart(allm), knee_model_own_joints=quart(own))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'results.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    f = lambda c: f'({c[0]:.2f}–{c[1]:.2f})' if c else '(3그룹 미만)'
    L = ['# v91b 추가 분석', '', '## 가림 수준 × 장면 (RTMW, @0.05·s)', '', '| 장면 | 가림 | 관절 | 그룹 | 선수+위치 정확도 (95% CI) | 상대 혼입 비율 (95% CI) |', '| --- | --- | ---: | ---: | --- | --- |']
    for sk, name in SCENES:
        for lv in ('L0', 'L1', 'L2'):
            t = table.get(f'{sk}|{lv}')
            if t: L.append(f"| {name} | {lv} | {t['joints']} | {t['groups']} | {t['acc']:.3f} {f(t['acc_ci'])} | {t['swap']:.3f} {f(t['swap_ci'])} |")
    q = lambda d: f"중앙값 {d['median']:.1f}°, IQR {d['q1']:.1f}–{d['q3']:.1f}° (n={d['n']})" if d else '—'
    L += ['', '## 2D 무릎각: 사람 사이 차이 대 모델 오차', '',
          f"- 주석자 1 대 주석자 2 (35장): {q(out['knee_human'])}",
          f"- RTMW 대 주석자 1, 같은 선수-측면: {q(out['knee_model_same_sides'])}",
          f"- RTMW 대 주석자 1, 174장 전체: {q(out['knee_model_all'])}; 자기 관절만 쓴 경우 {q(out['knee_model_own_joints'])}"]
    (OUT/'results.md').write_text('\n'.join(L) + '\n', encoding='utf-8'); print('\n'.join(L))


if __name__ == '__main__':
    main()
