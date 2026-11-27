"""v98 "why is it hard?" — EXPLORATORY joint-level logistic regression (.venv, numpy only).
Data: v88 merged human labels (174 frames, 28 groups), main model RTMO->RTMW, v88 rule (@0.05, auto link), judgeable joints (L0-L2).
Outcome 1: correct (owner + position). Outcome 2: opponent swap (among judgeable joints).
Predictors: occlusion level (L1, L2 vs L0), live (vs demo/drill), scene (leg entanglement vs comparison; ViCoS as its own indicator),
athlete size (own body-box diagonal / image diagonal, z-scored), two-athlete box overlap (IoU, z-scored), joint type (knee, ankle vs hip),
attire (gi vs no-gi; YouTube groups only, ViCoS attire not recorded).
Nested models show whether the scene effect survives adjustment. Uncertainty: cluster-robust (group) sandwich SE with G/(G-1)
correction AND group bootstrap (2,000 resamples, percentile). Output: data/derived/two_athlete/why_hard_v98/results.json + figure."""
import collections
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import box_fix_v88 as BF
import eda_v98 as EDA

D = HERE.parent.parent/'data/derived/two_athlete'
OUT = D/'why_hard_v98'
N_BOOT = 2000


def fit(X, y, iters=50):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ b))); w = p * (1 - p)
        H = X.T @ (X * w[:, None]) + 1e-8 * np.eye(X.shape[1]); g = X.T @ (y - p)
        step = np.linalg.solve(H, g); b += step
        if np.max(np.abs(step)) < 1e-9: break
    return b


def cluster_se(X, y, b, groups):
    p = 1 / (1 + np.exp(-(X @ b))); w = p * (1 - p)
    Hinv = np.linalg.inv(X.T @ (X * w[:, None]))
    meat = np.zeros((X.shape[1], X.shape[1])); G = 0
    for g in set(groups):
        idx = np.array([i for i, x in enumerate(groups) if x == g]); u = X[idx].T @ (y[idx] - p[idx]); meat += np.outer(u, u); G += 1
    V = Hinv @ meat @ Hinv * G / (G - 1)
    return np.sqrt(np.diag(V))


def rows():
    meta = {g: v for g, v in json.loads((D/'segment_selection_v76/group_meta_v82.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(BF.MERGED, 1).items() if any(f['review_status'] == 'complete' for f in r['frames'])}
    preds = {g: json.loads((D/'eval_inference_v77/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')) for g in ann}
    rs = [r for r in e9.evaluate(ann, preds, meta, 0.05) if r['outcome'] != 'undecidable']
    fr = {}
    for g, r in ann.items():
        man = {im['source_frame_index']: im for im in json.loads((EDA.PK/g/'manifest.json').read_text(encoding='utf-8'))['images']}
        for f in r['frames']:
            if f['review_status'] != 'complete': continue
            im = man[f['source_frame_index']]; idiag = math.hypot(im['width'], im['height'])
            A = {a['athlete_id']: a for a in f['athletes']}
            bx = {k: (a['body_box'] if a['identity_visibility'] == 'identifiable' and a['body_box'] else None) for k, a in A.items()}
            fr[(g, f['source_frame_index'])] = dict(iou=ev.iou(bx['A'], bx['B']) if bx['A'] and bx['B'] else 0.0,
                                                    size={k: (ev.diag(v) / idiag if v else None) for k, v in bx.items()})
    out = []
    for r in rs:
        m = meta[r['group']]; f = fr[(r['group'], r['source_frame_index'])]
        out.append(dict(group=r['group'], y=int(r['outcome'] == 'correct'), swap=int(r['outcome'] == 'opponent_swap'), occ=r['occlusion'],
                        live=int(m['activity'] == 'live'), scene=m['condition'], size=f['size'][r['athlete']], iou=f['iou'], jt=r['joint_type'],
                        gi=(1 if m['attire'] == 'gi' else 0 if m['attire'] == 'no_gi' else None), attire=m['attire']))
    return out


def design(R, terms, zstats):
    cols, names = [], []
    def add(name, v): cols.append(np.asarray(v, float)); names.append(name)
    add('절편', [1] * len(R))
    if 'scene' in terms:
        add('다리 얽힘(대 비교군)', [r['scene'] == 'leg_entanglement' for r in R]); add('ViCoS 실전 스파링(대 비교군)', [r['scene'] == 'vicos_live_sparring' for r in R])
    if 'occ' in terms:
        add('자기 가림 L1(대 L0)', [r['occ'] == 'L1' for r in R]); add('상대 가림 L2(대 L0)', [r['occ'] == 'L2' for r in R])
    if 'live' in terms: add('실전(대 시연·드릴)', [r['live'] for r in R])
    if 'size' in terms: add('선수 크기(+1 SD)', [(r['size'] - zstats['size'][0]) / zstats['size'][1] for r in R])
    if 'iou' in terms: add('두 선수 겹침 IoU(+1 SD)', [(r['iou'] - zstats['iou'][0]) / zstats['iou'][1] for r in R])
    if 'jt' in terms: add('무릎(대 엉덩이)', [r['jt'] == 'knee' for r in R]); add('발목(대 엉덩이)', [r['jt'] == 'ankle' for r in R])
    if 'gi' in terms: add('도복(대 노기)', [r['gi'] or 0 for r in R]); add('복장 혼합', [r['attire'] == 'mixed' for r in R])
    return np.column_stack(cols), names


MODELS = [('M0 장면만', ['scene']), ('M1 + 가림', ['scene', 'occ']), ('M2 + 실전', ['scene', 'occ', 'live']),
          ('M3 + 크기·겹침·관절 종류', ['scene', 'occ', 'live', 'size', 'iou', 'jt']),
          ('M4 + 복장(YouTube 25그룹만)', ['scene', 'occ', 'live', 'size', 'iou', 'jt', 'gi'])]


def run(R, outcome):
    zs = {k: (float(np.mean([r[k] for r in R])), float(np.std([r[k] for r in R]))) for k in ('size', 'iou')}
    res = {}
    for name, terms in MODELS:
        RR = [r for r in R if r['scene'] != 'vicos_live_sparring'] if 'gi' in terms else R
        X, names = design(RR, terms, zs); y = np.array([r[outcome] for r in RR], float); groups = [r['group'] for r in RR]
        if 'gi' in terms:  # ViCoS column is all zero in YouTube-only data
            keep = [i for i, n in enumerate(names) if not n.startswith('ViCoS')]; X = X[:, keep]; names = [names[i] for i in keep]
        b = fit(X, y); se = cluster_se(X, y, b, groups)
        by = collections.defaultdict(list)
        for i, g in enumerate(groups): by[g].append(i)
        gs = sorted(by); rng = random.Random(98); boots = []
        for _ in range(N_BOOT):
            idx = np.array([i for g in (rng.choice(gs) for _ in gs) for i in by[g]])
            Xb = X[idx]
            if np.linalg.matrix_rank(Xb) < X.shape[1]: continue
            try: boots.append(fit(Xb, y[idx]))
            except np.linalg.LinAlgError: continue
        boots = np.array(boots)
        p = 1 / (1 + np.exp(-(X @ b))); ll = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
        res[name] = dict(n=len(RR), groups=len(gs), loglik=ll, boot_ok=len(boots), terms={
            n: dict(beta=float(bb), OR=float(math.exp(bb)), OR_ci_cluster=[float(math.exp(bb - 1.96 * s)), float(math.exp(bb + 1.96 * s))],
                    OR_ci_boot=[float(math.exp(np.quantile(boots[:, j], .025))), float(math.exp(np.quantile(boots[:, j], .975)))] if len(boots) else None,
                    p_cluster=float(math.erfc(abs(bb / s) / math.sqrt(2))))
            for j, (n, bb, s) in enumerate(zip(names, b, se)) if n != '절편'})
    return res, zs


def main():
    sys.stdout.reconfigure(encoding='utf-8'); EDA.setup_font(); OUT.mkdir(parents=True, exist_ok=True)
    R = rows()
    out = dict(n_joints=len(R), groups=len({r['group'] for r in R}), correct_rate=float(np.mean([r['y'] for r in R])), swap_rate=float(np.mean([r['swap'] for r in R])))
    out['correct'], zs = run(R, 'y'); out['opponent_swap'], _ = run(R, 'swap'); out['zstats'] = zs
    # descriptive: scene composition of the covariates
    comp = {}
    for s in ('leg_entanglement', 'comparison', 'vicos_live_sparring'):
        rr = [r for r in R if r['scene'] == s]
        comp[s] = dict(n=len(rr), live=float(np.mean([r['live'] for r in rr])), L2=float(np.mean([r['occ'] == 'L2' for r in rr])), L1=float(np.mean([r['occ'] == 'L1' for r in rr])),
                       size=float(np.median([r['size'] for r in rr])), iou=float(np.median([r['iou'] for r in rr])), correct=float(np.mean([r['y'] for r in rr])))
    out['composition'] = comp
    (OUT/'results.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    # forest plot of the full model (M3): correct and opponent swap
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (oc, lab) in zip(axs, (('correct', '정답(선수+위치) 오즈비'), ('opponent_swap', '상대 혼입 오즈비'))):
        m = out[oc]['M3 + 크기·겹침·관절 종류']['terms']; names = list(m); ys = np.arange(len(names))[::-1]
        for yv, n in zip(ys, names):
            lo, hi = m[n]['OR_ci_boot']; good = (hi < 1) if oc == 'correct' else (lo > 1)
            ax.plot([lo, hi], [yv, yv], color='#4C78A8', lw=2); ax.plot(m[n]['OR'], yv, 'o', color='#E45756' if (hi < 1 or lo > 1) else '#4C78A8')
        ax.axvline(1, color='gray', ls='--', lw=1); ax.set_xscale('log'); ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10]
        ax.set_xticks(ticks, [str(t) for t in ticks]); ax.minorticks_off(); ax.set_xlim(0.08, 12); ax.set_xlabel(lab + ' (로그 축)')
        ax.set_yticks(ys, names, fontsize=9)
    axs[0].set_title('정답 여부', fontsize=10); axs[1].set_title('상대 관절 혼입 여부', fontsize=10)
    fig.suptitle(f"그림 W1. RTMW 관절 결과의 요인(탐색적 로지스틱 회귀 M3, 관절 {out['n_joints']}개, {out['groups']}그룹, 95% 그룹 bootstrap 구간; 빨강 = 구간이 1을 포함하지 않음)", fontsize=9.5)
    fig.tight_layout(); fig.savefig(OUT/'fig_w1_forest.png', facecolor='white', bbox_inches='tight'); plt.close(fig)
    print(json.dumps({k: {mm: {t: (round(v['OR'], 2), [round(x, 2) for x in v['OR_ci_boot']], [round(x, 2) for x in v['OR_ci_cluster']]) for t, v in out[k][mm]['terms'].items()} for mm in out[k]} for k in ('correct', 'opponent_swap')}, ensure_ascii=False, indent=1))
    print(json.dumps(comp, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
