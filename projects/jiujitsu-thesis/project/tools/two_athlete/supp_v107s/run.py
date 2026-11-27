"""v107s supplementary analysis (.venv, CPU only; plan docs/supp_plan_v107s.md fixed before scoring).
Re-scores the STORED predictions of the 7 frozen models on the main evaluation (38 groups, 234 frames) under
joint-score threshold T x athlete-linking rule L x position threshold P, and runs the paired group bootstrap + rank stability.
Usage: run.py grid | stats      Output: data/derived/two_athlete/supp_v107s/{grid.json, stats.json}"""
import collections
import itertools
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
OUT = D/'supp_v107s'
MODELS = ['rtmo_rtmw', 'vitpose_b', 'pmpose_s', 'rtmo_l', 'bmp_v2', 'rtmo_dwpose', 'yolo11x_pose']
AP_DEFAULT = {'rtmo_rtmw': 0.555, 'vitpose_b': 0.408, 'pmpose_s': 0.448, 'rtmo_l': 0.483, 'bmp_v2': 0.488, 'rtmo_dwpose': 0.278, 'yolo11x_pose': 0.333}  # paper table 8
TS = [0.0, 0.1, 0.2, 0.3, 0.5]; LS = ['iou', 'center', 'kpin']; PS = [0.05, 0.10]
ORIG_MATCH = ev.match_athletes


def load():
    meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = e8.load_slot(B/'annotations', 1)
    ann = {g: r for g, r in ann.items() if g in meta}
    assert not any(g in {f'G{i}' for i in range(81, 100)} for g in ann), 'G81+ must not be used'
    preds = {m: {g: json.loads((B/'inference'/m/f'{g}.json').read_text(encoding='utf-8')) for g in ann} for m in MODELS}
    return meta, ann, preds


def assign_best(gt_boxes, preds, score_fn, allowed, better):
    """Brute-force one-to-one assignment (<=2 GT athletes): maximise #pairs, then total score (better = max or min)."""
    ids = [a for a, b in gt_boxes.items() if b is not None]
    best, key = {a: None for a in gt_boxes}, None
    for k in range(min(len(ids), len(preds)), -1, -1):
        for chosen in itertools.permutations(range(len(preds)), k):
            for subset in itertools.combinations(ids, k):
                pairs = list(zip(subset, chosen))
                vals = [score_fn(gt_boxes[a], preds[p]) for a, p in pairs]
                if not all(allowed(v) for v in vals): continue
                tot = sum(vals); kk = (k, tot if better == 'max' else -tot)
                if key is None or kk > key: key = kk; best = {a: None for a in gt_boxes}; best.update(dict(pairs))
        if key is not None and key[0] == k: break
    return best


def center_dist(gb, p):
    c = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    return ev.dist(c(gb), c(p['box_xyxy'])) / ev.diag(gb)


def kp_inside(gb, p):
    pts = [(x, y) for (x, y), s in zip(p['xy'][:17], p['scores'][:17]) if s is not None and s >= ev.SCORE_MIN]
    if not pts: return 0.0
    return sum(gb[0] <= x <= gb[2] and gb[1] <= y <= gb[3] for x, y in pts) / len(pts)


LINK = {'iou': ORIG_MATCH,
        'center': lambda g, P: assign_best(g, P, center_dist, lambda v: v <= 0.5, 'min'),
        'kpin': lambda g, P: assign_best(g, P, kp_inside, lambda v: v >= 0.5, 'max')}


def setting(T, L):
    ev.SCORE_MIN = T; ev.match_athletes = LINK[L]


def summarize(rows):
    sc = [r for r in rows if r['outcome'] != 'undecidable']; n = len(sc)
    c = collections.Counter(r['outcome'] for r in sc)
    occ = {lv: (lambda s: sum(r['outcome'] == 'correct' for r in s) / len(s) if s else None)([r for r in sc if r['occlusion'] == lv]) for lv in ('L0', 'L1', 'L2')}
    return dict(n=n, accuracy=c['correct'] / n, swap=c['opponent_swap'] / n, drift=c['position_drift'] / n, missing=c['missing'] / n,
                n_swap=c['opponent_swap'], n_drift=c['position_drift'], occ=occ)


def knee(ann, preds, meta, P):
    recs = e9.knee_angles(ann, preds, meta, P); av = [r for r in recs if r['available']]
    med = lambda v: sorted(v)[len(v) // 2] if v else None
    return dict(available=len(av), own=med([r['abs_error'] for r in av if not r['opponent_sourced']]),
                opp=med([r['abs_error'] for r in av if r['opponent_sourced']]), opp_rate=sum(r['opponent_sourced'] for r in av) / len(av) if av else None)


def ranks(vals):
    order = sorted(vals, key=lambda m: -vals[m]); return {m: i + 1 for i, m in enumerate(order)}


def grid():
    sys.stdout.reconfigure(encoding='utf-8'); meta, ann, preds = load(); out = {}
    try:
        for T, L, P in itertools.product(TS, LS, PS):
            setting(T, L); res = {}
            for m in MODELS:
                res[m] = summarize(e9.evaluate(ann, preds[m], meta, P))
            kn = knee(ann, preds['rtmo_rtmw'], meta, P)
            acc = {m: res[m]['accuracy'] for m in MODELS}; r_our, r_ap = ranks(acc), ranks(AP_DEFAULT)
            rt = res['rtmo_rtmw']; o = rt['occ']
            C = dict(C1=rt['swap'] > rt['drift'],
                     C2=o['L0'] > o['L1'] > o['L2'],
                     C2_models=sum(res[m]['occ']['L0'] > res[m]['occ']['L1'] > res[m]['occ']['L2'] for m in MODELS),
                     C3=r_our['vitpose_b'] < r_ap['vitpose_b'] and r_our['bmp_v2'] > r_ap['bmp_v2'],
                     C4=(kn['own'] is not None and kn['opp'] is not None and kn['opp'] >= 3 * kn['own']))
            key = f'T={T}|L={L}|P={P}'
            out[key] = dict(models=res, knee_rtmw=kn, ranks_ours=r_our, conclusions=C)
            print(key, f"RTMW acc={rt['accuracy']:.3f} swap={rt['swap']:.3f} drift={rt['drift']:.3f} occ={o['L0']:.3f}/{o['L1']:.3f}/{o['L2']:.3f} "
                  f"knee own/opp={kn['own']:.1f}/{kn['opp']:.1f} ranks={[r_our[m] for m in MODELS]} C={C}", flush=True)
    finally:
        ev.SCORE_MIN = 0.3; ev.match_athletes = ORIG_MATCH
    out['_all_hold'] = {c: all(v['conclusions'][c] for k, v in out.items() if not k.startswith('_')) for c in ('C1', 'C2', 'C3', 'C4')}
    OUT.mkdir(parents=True, exist_ok=True); (OUT/'grid.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('ALL HOLD', out['_all_hold'])


def kendall(a, b):
    ms = list(a); c = d = 0
    for i, j in itertools.combinations(ms, 2):
        s = (a[i] - a[j]) * (b[i] - b[j]); c += s > 0; d += s < 0
    return (c - d) / (c + d) if c + d else 0.0


def stats():
    sys.stdout.reconfigure(encoding='utf-8'); meta, ann, preds = load(); ev.SCORE_MIN = 0.3; ev.match_athletes = ORIG_MATCH
    # per-group correct / scored for each model (default setting)
    per = {}
    for m in MODELS:
        rows = e9.evaluate(ann, preds[m], meta, 0.05); by = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            if r['outcome'] == 'undecidable': continue
            by[r['group']][0] += r['outcome'] == 'correct'; by[r['group']][1] += 1
        per[m] = by
    gs = sorted(ann); rng = random.Random(107); diffs = {m: [] for m in MODELS[1:]}
    acc = lambda m, smp: sum(per[m][g][0] for g in smp) / sum(per[m][g][1] for g in smp)
    for _ in range(2000):
        smp = [rng.choice(gs) for _ in gs]; a0 = acc('rtmo_rtmw', smp)
        for m in MODELS[1:]: diffs[m].append(a0 - acc(m, smp))
    full = {m: acc(m, gs) for m in MODELS}; comp = {}
    for m, v in diffs.items():
        v.sort(); p = 2 * min(sum(x <= 0 for x in v), sum(x >= 0 for x in v)) / len(v)
        comp[m] = dict(diff=full['rtmo_rtmw'] - full[m], lo=v[int(.025 * len(v))], hi=v[int(.975 * len(v)) - 1], p=min(1.0, p))
    order = sorted(comp, key=lambda m: comp[m]['p']); k = len(order); prev = 0.0
    for i, m in enumerate(order):
        adj = min(1.0, max(prev, (k - i) * comp[m]['p'])); comp[m]['p_holm'] = adj; prev = adj; comp[m]['sig'] = adj < 0.05
    # rank stability with AP recomputed per resample
    with e9.with_hips():
        gt = {(g, f['source_frame_index']): O.gt_instances(f) for g, r in ann.items() for f in r['frames']
              if f['review_status'] == 'complete' and f['shot_or_replay_transition'] is not True}
        gt = {k_: v for k_, v in gt.items() if v}
        pp = {m: {(g, f['source_frame_index']): f['people'] for g, doc in preds[m].items() for f in e9.add_hips(doc)['frames']} for m in MODELS}
        ap_full = {m: O.evaluate_ap(gt, pp[m], 1.0)['AP'] for m in MODELS}
        rng = random.Random(108); taus = []; cnt = collections.Counter(); N = 1000
        for _ in range(N):
            smp = [rng.choice(gs) for _ in gs]
            fr = {}; pr = {m: {} for m in MODELS}
            for rep, g in enumerate(smp):
                for (gg, fi), v in gt.items():
                    if gg != g: continue
                    fr[(rep, fi)] = v
                    for m in MODELS: pr[m][(rep, fi)] = pp[m].get((gg, fi), [])
            ap = {m: O.evaluate_ap(fr, pr[m], 1.0)['AP'] for m in MODELS}
            ours = {m: acc(m, smp) for m in MODELS}
            ro, ra = ranks(ours), ranks(ap); taus.append(kendall(ro, ra))
            cnt['ours_vit2_bmp4'] += ro['vitpose_b'] == 2 and ro['bmp_v2'] == 4
            cnt['ap_vit5_bmp2'] += ra['vitpose_b'] == 5 and ra['bmp_v2'] == 2
            cnt['vit_better_in_ours'] += ro['vitpose_b'] < ra['vitpose_b']
            cnt['bmp_worse_in_ours'] += ro['bmp_v2'] > ra['bmp_v2']
            cnt['both_flips'] += ro['vitpose_b'] < ra['vitpose_b'] and ro['bmp_v2'] > ra['bmp_v2']
    taus.sort()
    out = dict(paired=comp, accuracy_full=full, ap_full_recomputed=ap_full, ranks_full_ours=ranks(full), ranks_full_ap=ranks(ap_full),
               tau_full=kendall(ranks(full), ranks(ap_full)), tau_ci=[taus[int(.025 * N)], taus[int(.975 * N) - 1]],
               rank_stability={k_: v / N for k_, v in cnt.items()}, n_boot_paired=2000, n_boot_rank=N)
    (OUT/'stats.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    {'grid': grid, 'stats': stats}[sys.argv[1]]()
