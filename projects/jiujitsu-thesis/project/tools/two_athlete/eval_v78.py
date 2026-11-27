"""v78 evaluation = eval_v77 scoring + (1) ordered left/right matching for joints whose side is confident,
(2) strata by group metadata (attire, demo/live, background people, referee, text overlay, handheld),
(3) inter-annotator agreement. Main analysis axis: per-joint occlusion level; entanglement vs comparison is secondary.
Results are only meaningful with real human annotations; synthetic inputs must be labelled synthetic."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import eval_v77 as ev

META_FIELDS = ('attire', 'activity', 'camera', 'flag_background_people', 'flag_referee', 'flag_text_overlay', 'flag_handheld')
MIN_GROUPS_FOR_CI = 3
OCC_ORDER = ('L0', 'L1', 'L2', 'L3')


def ordered(gt_points, cands):
    """Side-preserving matching: GT left_knee only matches predicted left_knee (score>=threshold)."""
    by = {c[0]: c for c in cands}
    return {n: by.get(n) for n, _ in gt_points}


def evaluate(annotations, predictions, meta, thr, mode='auto', matching='unordered'):
    original = ev.unordered
    try:
        if matching == 'ordered': ev.unordered = ordered
        rows = ev.evaluate(annotations, predictions, meta, thr, mode)
    finally:
        ev.unordered = original
    for r in rows:
        m = meta[r['group']]
        for k in META_FIELDS: r[k] = m.get(k)
    if matching == 'ordered':
        rows = [r for r in rows if not r['lr_uncertain']]
    return rows


def stratum(rows, keys):
    out = {}
    for combo in sorted({tuple(str(r[k]) for k in keys) for r in rows}):
        sub = [r for r in rows if tuple(str(r[k]) for k in keys) == combo]
        c, n = ev.rate(sub); groups = len({r['group'] for r in sub if r['outcome'] != 'undecidable'})
        out[' | '.join(combo)] = dict(groups=groups, correct=c, scored=n, rate=c/n if n else None,
            ci=ev.bootstrap(sub) if groups >= MIN_GROUPS_FOR_CI else None,
            ci_note=None if groups >= MIN_GROUPS_FOR_CI else f'<{MIN_GROUPS_FOR_CI} groups: descriptive only',
            outcomes={o: sum(r['outcome'] == o for r in sub) for o in ev.OUTCOMES})
    return out


def summarize(rows, label):
    s = ev.summarize(rows, label)
    s['primary_axis'] = 'occlusion'
    s['by_occlusion'] = stratum(rows, ('occlusion',))
    s['secondary'] = dict(by_condition=stratum(rows, ('condition',)), by_occlusion_condition=stratum(rows, ('occlusion', 'condition')),
                          by_condition_activity=stratum(rows, ('condition', 'activity')), by_condition_attire=stratum(rows, ('condition', 'attire')),
                          by_position=stratum(rows, ('position_name',)))
    s['flags'] = {k: stratum(rows, (k,)) for k in ('flag_background_people', 'flag_referee', 'flag_text_overlay', 'flag_handheld', 'camera')}
    return s


# ---------- inter-annotator agreement ----------
def kappa(pairs, categories, weights=None):
    """Cohen's kappa; weights='linear' uses the given category order as ordinal."""
    n = len(pairs)
    if not n: return None
    k = len(categories); idx = {c: i for i, c in enumerate(categories)}
    w = [[(abs(i-j)/(k-1) if weights == 'linear' else float(i != j)) for j in range(k)] for i in range(k)]
    obs = [[0]*k for _ in range(k)]
    for a, b in pairs: obs[idx[a]][idx[b]] += 1
    ra = [sum(row) for row in obs]; cb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    do = sum(w[i][j]*obs[i][j] for i in range(k) for j in range(k)) / n
    de = sum(w[i][j]*ra[i]*cb[j] for i in range(k) for j in range(k)) / (n*n)
    return 1 - do/de if de else None


def agreement(rev1, rev2, threshold=0.05):
    """Compare two independent annotations of the same packet (complete frames in both)."""
    occ, pos, ident, dists, ab_swaps, frames = [], [], [], [], 0, 0
    for f1, f2 in zip(rev1['frames'], rev2['frames']):
        if f1['source_frame_index'] != f2['source_frame_index']: raise ValueError('Frame mismatch')
        if f1['review_status'] != 'complete' or f2['review_status'] != 'complete': continue
        frames += 1
        pos.append((str(f1['position_name']), str(f2['position_name'])))
        a1 = {a['athlete_id']: a for a in f1['athletes']}; a2 = {a['athlete_id']: a for a in f2['athletes']}
        # detect A/B label swap between annotators by body-box IoU
        same = sum(ev.iou(a1[x]['body_box'], a2[x]['body_box']) for x in 'AB' if a1[x]['body_box'] and a2[x]['body_box'])
        cross = sum(ev.iou(a1[x]['body_box'], a2[y]['body_box']) for x, y in (('A', 'B'), ('B', 'A')) if a1[x]['body_box'] and a2[y]['body_box'])
        swap = cross > same
        ab_swaps += swap
        for x in 'AB':
            y = ('B' if x == 'A' else 'A') if swap else x
            p, q = a1[x], a2[y]
            ident.append((p['identity_visibility'], q['identity_visibility']))
            for jtype, names in ev.JOINT_TYPES.items():
                for n in names: occ.append((p['keypoints'][n]['occlusion'], q['keypoints'][n]['occlusion']))
                g1 = [(n, p['keypoints'][n]['xy']) for n in names if p['keypoints'][n]['xy'] is not None]
                c2 = [(n, q['keypoints'][n]['xy'], 1.0) for n in names if q['keypoints'][n]['xy'] is not None]
                if not g1 or not c2 or not p['body_box']: continue
                match = ev.unordered(g1, c2) if (p['lr_uncertain'] or q['lr_uncertain']) else ordered(g1, c2)
                s = ev.diag(p['body_box'])
                for n, xy in g1:
                    m = match.get(n)
                    if m: dists.append(ev.dist(xy, m[1]) / s)
    occ_cats = ['unreviewed', *OCC_ORDER]
    dists.sort()
    return dict(frames_compared=frames, ab_label_swaps=ab_swaps,
                occlusion_exact=sum(a == b for a, b in occ)/len(occ) if occ else None,
                occlusion_kappa=kappa(occ, occ_cats), occlusion_kappa_linear=kappa([p for p in occ if 'unreviewed' not in p], list(OCC_ORDER), 'linear'),
                occlusion_confusion=dict(Counter(f'{a}->{b}' for a, b in occ)),
                position_kappa=kappa(pos, sorted({c for p in pos for c in p})),
                identity_exact=sum(a == b for a, b in ident)/len(ident) if ident else None,
                coord_pairs=len(dists), coord_within_threshold=sum(d <= threshold for d in dists)/len(dists) if dists else None,
                coord_median_norm_dist=dists[len(dists)//2] if dists else None, threshold=threshold)


def load_slot(root, slot):
    out = {}
    for head in sorted(Path(root).glob(f'*/reviewer_{slot}/head.json')):
        rev = json.loads(head.read_text(encoding='utf-8'))['revision']
        out[head.parent.parent.name] = json.loads((head.parent/'revisions'/f'{rev}.json').read_text(encoding='utf-8'))['review']
    return out


def run(annotations, pred_root, meta, models, synthetic):
    result = dict(synthetic=synthetic, warning='SYNTHETIC annotations: not a result' if synthetic else None,
                  protocol='docs/eval_protocol_v76.md (+v78: occlusion primary axis, ordered subset, metadata strata, agreement)',
                  thresholds=ev.THRESHOLDS, models={})
    for model in models:
        preds = {g: json.loads((Path(pred_root)/model/(g+'.json')).read_text(encoding='utf-8')) for g in annotations}
        res = {}
        for thr in ev.THRESHOLDS:
            for mode in ('auto', 'oracle_assignment'):
                res[f'{mode}@{thr}'] = summarize(evaluate(annotations, preds, meta, thr, mode), f'{model} {mode} {thr}')
            res[f'auto_ordered_side@{thr}'] = summarize(evaluate(annotations, preds, meta, thr, 'auto', 'ordered'), f'{model} ordered {thr}')
        result['models'][model] = res
    return result


def report(result):
    lines = [ev.report(result).rstrip(), '', '## 가림 수준별(주 분석 축) — 소유권+위치 정확도', '',
             '| 모델 | 모드@문턱 | L0 | L1 | L2 |', '| --- | --- | --- | --- | --- |']
    f = lambda d: '-' if not d or d['rate'] is None else f"{d['rate']:.3f} (n={d['scored']}, g={d['groups']})"
    for m, res in result['models'].items():
        for k, s in res.items():
            o = s['by_occlusion']
            lines.append(f"| {m} | {k} | {f(o.get('L0'))} | {f(o.get('L1'))} | {f(o.get('L2'))} |")
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    base = Path('D:/Assign/JIUJITSU')
    p = argparse.ArgumentParser()
    p.add_argument('--annotations', type=Path, default=base/'data/annotations/eval_v77')
    p.add_argument('--predictions', type=Path, default=base/'data/derived/two_athlete/eval_inference_v77')
    p.add_argument('--meta', type=Path, default=base/'data/derived/two_athlete/segment_selection_v76/group_meta_v78.json')
    p.add_argument('--models', nargs='+', default=['rtmo_rtmw', 'rtmo_l', 'rtmo_dwpose', 'yolo11x_pose'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--synthetic', action='store_true')
    a = p.parse_args()
    meta = {g: v for g, v in json.loads(a.meta.read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = load_slot(a.annotations, 1)
    if not ann: raise SystemExit('No saved annotations found; nothing to evaluate')
    res = run(ann, a.predictions, meta, a.models, a.synthetic)
    second = load_slot(a.annotations, 2)
    res['agreement'] = {g: agreement(ann[g], second[g]) for g in second if g in ann}
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (a.output/'results.md').write_text(report(res), encoding='utf-8')
    print(report(res))
