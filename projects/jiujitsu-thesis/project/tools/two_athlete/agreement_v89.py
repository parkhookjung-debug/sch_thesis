"""v89 inter-annotator agreement: annotator 1 (merged v88 copy = points + repaired boxes) vs annotator 2
(data/annotations/annotator2_v89 or a returned bundle's annotations folder). Frames compared = complete in both.
Measures: A/B label agreement, identity, occlusion (exact, Cohen kappa, linear-weighted kappa), position kappa,
coordinate distance / annotator-1 box diagonal (<=0.05, <=0.10, median; by joint type and occlusion),
ownership agreement (annotator 2's nearest same-type point belongs to the same athlete), body-box IoU,
group bootstrap 95% CI for the main proportions. Never edits either store.
Usage (.venv): python agreement_v89.py [--a2 <annotations dir>] [--out <dir>]"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import box_fix_v88 as BF
import eval_v77 as ev
from eval_v78 import kappa

ROOT = HERE.parent.parent
A2 = ROOT/'data/annotations/annotator2_v89'
SEL = ROOT/'data/annotations/annotator2_selection_v89.json'
OUT = ROOT/'data/derived/two_athlete/agreement_v89'
JT = {'hip': ('left_hip', 'right_hip'), 'knee': ('left_knee', 'right_knee'), 'ankle': ('left_ankle', 'right_ankle')}
OCC = ('L0', 'L1', 'L2', 'L3')
# Annotator-2 ID spellings seen in the store -> canonical ID (owner, 2026-10-09: one reviewer; variants are typing slips).
# Applied in analysis only; stored annotations are never edited.
A2_ID_CANON = '임관우'
A2_ID_VARIANTS = ('임관웉', '임관웉ㅌ', '임관우3')
POS = ('ashi_garami', 'outside_ashi', 'saddle', 'fifty_fifty', 'other_entanglement', 'non_entanglement')


def load_store(root, slot):
    out = {}
    for head in sorted(Path(root).glob(f'*/reviewer_{slot}/head.json')):
        _, c = BF.latest(head.parent); out[head.parent.parent.name] = c['review']
    return out


def ab_map(f1, f2):
    """Return {annotator1 id: annotator2 id}; swapped if the cross-label pairing fits better.
    Joint distance decides first (entangled athletes' whole-body boxes overlap heavily, so box IoU is unreliable);
    box IoU is used only when neither pairing has comparable joints."""
    a1 = {a['athlete_id']: a for a in f1['athletes']}; a2 = {a['athlete_id']: a for a in f2['athletes']}
    def jd(pairs):
        d = [ev.dist(a1[x]['keypoints'][n]['xy'], a2[y]['keypoints'][n]['xy']) for x, y in pairs for n in a1[x]['keypoints']
             if a1[x]['keypoints'][n]['xy'] and a2[y]['keypoints'][n]['xy']]
        return statistics.mean(d) if d else None
    same_d, cross_d = jd((('A', 'A'), ('B', 'B'))), jd((('A', 'B'), ('B', 'A')))
    if same_d is not None and cross_d is not None: swap = cross_d < same_d
    elif same_d is not None or cross_d is not None: swap = same_d is None
    else:
        def boxscore(pairs): return sum(ev.iou(a1[x]['body_box'], a2[y]['body_box']) for x, y in pairs if a1[x]['body_box'] and a2[y]['body_box'])
        swap = boxscore((('A', 'B'), ('B', 'A'))) > boxscore((('A', 'A'), ('B', 'B')))
    return ({'A': 'B', 'B': 'A'} if swap else {'A': 'A', 'B': 'B'}), swap


def compare(r1, r2, frames_sel=None):
    """Row-level comparison. r1/r2: {group: review}. Returns dict of row lists."""
    rows = dict(frames=[], occ=[], ident=[], coord=[], own=[], box=[])
    for g, rv2 in r2.items():
        if g not in r1: continue
        f1s = {f['source_frame_index']: f for f in r1[g]['frames']}
        for f2 in rv2['frames']:
            i = f2['source_frame_index']; f1 = f1s.get(i)
            if frames_sel and i not in frames_sel.get(g, ()): continue
            if not f1 or f1['review_status'] != 'complete' or f2['review_status'] != 'complete': continue
            m, swap = ab_map(f1, f2)
            rows['frames'].append(dict(group=g, frame=i, ab_swap=swap, pos1=f1['position_name'], pos2=f2['position_name'],
                                       trans1=f1['shot_or_replay_transition'], trans2=f2['shot_or_replay_transition']))
            a1 = {a['athlete_id']: a for a in f1['athletes']}; a2 = {a['athlete_id']: a for a in f2['athletes']}
            for x in 'AB':
                p, q, o = a1[x], a2[m[x]], a2[m['B' if x == 'A' else 'A']]
                rows['ident'].append(dict(group=g, a=p['identity_visibility'], b=q['identity_visibility']))
                if p['body_box'] and q['body_box']: rows['box'].append(dict(group=g, iou=ev.iou(p['body_box'], q['body_box'])))
                for jt, names in JT.items():
                    for n in names:
                        rows['occ'].append(dict(group=g, jt=jt, a=p['keypoints'][n]['occlusion'], b=q['keypoints'][n]['occlusion']))
                    if not p['body_box']: continue
                    s = ev.diag(p['body_box'])
                    g1 = [(n, p['keypoints'][n]['xy']) for n in names if p['keypoints'][n]['xy']]
                    own = [(n, q['keypoints'][n]['xy'], 1.0) for n in names if q['keypoints'][n]['xy']]
                    opp = [(n, o['keypoints'][n]['xy']) for n in names if o['keypoints'][n]['xy']]
                    unordered = p['lr_uncertain'] or q['lr_uncertain']
                    match = ev.unordered(g1, own) if unordered else {n: next((c for c in own if c[0] == n), None) for n, _ in g1}
                    for n, xy in g1:
                        lvl = p['keypoints'][n]['occlusion']; c = match.get(n)
                        d = ev.dist(xy, c[1]) / s if c else None
                        rows['coord'].append(dict(group=g, jt=jt, occ=lvl, d=d))
                        cands = [('own', ev.dist(xy, c2[1])) for c2 in own] + [('opp', ev.dist(xy, c2[1])) for c2 in opp]
                        if cands: rows['own'].append(dict(group=g, jt=jt, occ=lvl, agree=min(cands, key=lambda t: t[1])[0] == 'own'))
    return rows


def boot(rows, fn, n=2000, seed=89):
    groups = sorted({r['group'] for r in rows})
    if len(groups) < 3: return None
    by = defaultdict(list)
    for r in rows: by[r['group']].append(r)
    rng, vals = random.Random(seed), []
    for _ in range(n):
        sample = [r for g in (rng.choice(groups) for _ in groups) for r in by[g]]
        v = fn(sample)
        if v is not None: vals.append(v)
    vals.sort()
    return dict(lo=vals[int(0.025*len(vals))], hi=vals[int(0.975*len(vals)) - 1], groups=len(groups)) if vals else None


def frac(rows, key, test):
    v = [test(r[key]) for r in rows if r[key] is not None]
    return sum(v)/len(v) if v else None


def summarize(rows):
    F, O, C, W = rows['frames'], rows['occ'], rows['coord'], rows['own']
    occ_pairs = [(r['a'], r['b']) for r in O if r['a'] in OCC and r['b'] in OCC]
    pos_pairs = [(r['pos1'], r['pos2']) for r in F if r['pos1'] in POS and r['pos2'] in POS]
    ent = lambda p: 'no' if p == 'non_entanglement' else 'yes'
    within = lambda t: (lambda rs: frac(rs, 'd', lambda d: d <= t))
    own_rate = lambda rs: (sum(r['agree'] for r in rs)/len(rs)) if rs else None
    out = dict(
        frames_compared=len(F), groups=len({r['group'] for r in F}), ab_label_swaps=sum(r['ab_swap'] for r in F),
        identity_exact=(sum(r['a'] == r['b'] for r in rows['ident'])/len(rows['ident'])) if rows['ident'] else None,
        transition_exact=(sum(r['trans1'] == r['trans2'] for r in F)/len(F)) if F else None,
        occlusion=dict(n=len(occ_pairs), exact=(sum(a == b for a, b in occ_pairs)/len(occ_pairs)) if occ_pairs else None,
                       kappa=kappa(occ_pairs, list(OCC)), kappa_linear=kappa(occ_pairs, list(OCC), 'linear'),
                       confusion={f'{a}->{b}': c for (a, b), c in sorted(Counter(occ_pairs).items())},
                       by_joint={jt: kappa([(r['a'], r['b']) for r in O if r['jt'] == jt and r['a'] in OCC and r['b'] in OCC], list(OCC)) for jt in JT}),
        position=dict(n=len(pos_pairs), exact=(sum(a == b for a, b in pos_pairs)/len(pos_pairs)) if pos_pairs else None,
                      kappa=kappa(pos_pairs, list(POS)), kappa_entangled_vs_not=kappa([(ent(a), ent(b)) for a, b in pos_pairs], ['yes', 'no'])),
        coordinates=dict(n_annotator1_points=len(C), n_matched=sum(r['d'] is not None for r in C),
                         within_005=within(0.05)(C), within_005_ci=boot(C, within(0.05)), within_010=within(0.10)(C),
                         median=statistics.median([r['d'] for r in C if r['d'] is not None]) if any(r['d'] is not None for r in C) else None,
                         by_joint={jt: within(0.05)([r for r in C if r['jt'] == jt]) for jt in JT},
                         by_occlusion={lv: dict(n=sum(r['occ'] == lv for r in C), within_005=within(0.05)([r for r in C if r['occ'] == lv])) for lv in OCC[:3]}),
        ownership=dict(n=len(W), agree=own_rate(W), ci=boot(W, own_rate),
                       by_occlusion={lv: dict(n=sum(r['occ'] == lv for r in W), agree=own_rate([r for r in W if r['occ'] == lv])) for lv in OCC[:3]}),
        body_box_iou=dict(n=len(rows['box']), median=statistics.median([r['iou'] for r in rows['box']]) if rows['box'] else None),
    )
    return out


def report(s):
    f = lambda v: '—' if v is None else (f'{v:.3f}' if isinstance(v, float) else str(v))
    ci = lambda c: f" ({c['lo']:.3f}–{c['hi']:.3f}, {c['groups']}그룹)" if c else ''
    o, p, c, w = s['occlusion'], s['position'], s['coordinates'], s['ownership']
    by_occ = ' / '.join('{} (n={})'.format(f(c['by_occlusion'][l]['within_005']), c['by_occlusion'][l]['n']) for l in OCC[:3])
    L = ['# v89 주석자 간 일치도', '', f"비교 프레임 {s['frames_compared']}장 · {s['groups']}그룹 · A/B 지정 뒤바뀜 {s['ab_label_swaps']}장", '',
         '| 항목 | 값 |', '| --- | --- |',
         f"| 선수 식별 일치 | {f(s['identity_exact'])} |", f"| 장면 전환 일치 | {f(s['transition_exact'])} |",
         f"| 가림 L0–L3 일치율 / κ / 선형 가중 κ (n={o['n']}) | {f(o['exact'])} / {f(o['kappa'])} / {f(o['kappa_linear'])} |",
         f"| 가림 κ 관절별 (고관절/무릎/발목) | {' / '.join(f(o['by_joint'][j]) for j in JT)} |",
         f"| 자세 일치율 / κ / 얽힘 여부 κ (n={p['n']}) | {f(p['exact'])} / {f(p['kappa'])} / {f(p['kappa_entangled_vs_not'])} |",
         f"| 좌표 0.05·s 이내 (n={c['n_annotator1_points']}, 대응 {c['n_matched']}) | {f(c['within_005'])}{ci(c['within_005_ci'])} |",
         f"| 좌표 0.10·s 이내 / 거리 중앙값(·s) | {f(c['within_010'])} / {f(c['median'])} |",
         f"| 좌표 0.05·s 이내 관절별 (고관절/무릎/발목) | {' / '.join(f(c['by_joint'][j]) for j in JT)} |",
         f"| 좌표 0.05·s 이내 가림별 (L0/L1/L2) | {by_occ} |",
         f"| 소유권 일치 (n={w['n']}) | {f(w['agree'])}{ci(w['ci'])} |",
         f"| 소유권 일치 가림별 (L0/L1/L2) | {' / '.join(f(w['by_occlusion'][l]['agree']) for l in OCC[:3])} |",
         f"| 몸 박스 IoU 중앙값 (n={s['body_box_iou']['n']}) | {f(s['body_box_iou']['median'])} |", '',
         '가림 혼동(주석자1→주석자2): ' + ', '.join(f'{k} {v}' for k, v in o['confusion'].items()), '',
         's = 주석자 1의 (수정된) 몸 박스 대각선. 소유권 일치 = 주석자 1 점에서 가장 가까운 주석자 2의 같은 종류 점이 같은 선수의 것인 비율.']
    return '\n'.join(L) + '\n'


def main():
    a = argparse.ArgumentParser(); a.add_argument('--a2', type=Path, default=A2); a.add_argument('--out', type=Path, default=OUT)
    x = a.parse_args(); sys.stdout.reconfigure(encoding='utf-8')
    r1 = load_store(BF.MERGED, '1'); r2 = load_store(x.a2, '2')
    if not r2: raise SystemExit(f'No annotator-2 reviews under {x.a2}')
    sel = {g: set(v) for g, v in json.loads(SEL.read_text(encoding='utf-8'))['frames'].items()}
    s = summarize(compare(r1, r2, sel))
    ids = sorted({r['reviewer_id'] for r in r2.values()})
    s['annotator2_id'] = dict(canonical=A2_ID_CANON, stored_ids=ids, by_group={g: r['reviewer_id'] for g, r in r2.items()},
                              unrecognized=[i for i in ids if i != A2_ID_CANON and i not in A2_ID_VARIANTS])
    x.out.mkdir(parents=True, exist_ok=True)
    (x.out/'agreement.json').write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding='utf-8')
    (x.out/'agreement.md').write_text(report(s), encoding='utf-8')
    print(report(s))


if __name__ == '__main__':
    main()
