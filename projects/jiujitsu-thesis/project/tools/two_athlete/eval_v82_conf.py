"""v82: does a model's own confidence flag its errors? (no extra annotation; uses v79 labels)
Signals per GT joint (auto athlete assignment, joint matched within athlete as in eval_v79, but WITHOUT the 0.3 cut so every
assigned prediction keeps its signal):
  rtmo_rtmw: score | pmpose_s: score (pred. OKS), presence prob, visibility prob | bmp_v2: score, presence
Reports per signal: AUROC(signal -> correct), AUROC(signal -> NOT opponent_swap among assigned), swap/drift share among the
most confident predictions (signal >= 0.8 and top quartile), and AUROC(1 - visibility -> GT occluded L2/L3) for joints whose
athlete was matched. Results are only meaningful with real human labels; synthetic inputs must be labelled synthetic."""
import argparse
import copy
import json
from pathlib import Path

import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9

D = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
SIGNALS = {'rtmo_rtmw': {'score': None}, 'pmpose_s': {'score': None, 'presence': 'keypoints_probs', 'visibility': 'keypoints_visible'},
           'bmp_v2': {'score': None, 'presence': 'presence'}}
ROOT = {'rtmo_rtmw': D/'eval_inference_v77', 'pmpose_s': D/'eval_inference_v80', 'bmp_v2': D/'eval_inference_v80'}
IDX = dict(left_hip=11, right_hip=12, left_knee=13, right_knee=14, left_ankle=15, right_ankle=16)


def with_signal(doc, field):
    """Copy predictions with `lower[*].score` replaced by the chosen signal (hips included)."""
    doc = e9.add_hips(doc)
    if field is None: return doc
    out = copy.deepcopy(doc)
    for f in out['frames']:
        for p in f['people']:
            arr = p['probs'][field] if 'probs' in p and field in p['probs'] else p.get(field)
            if arr is None: raise ValueError(f'signal {field} missing')
            for n, i in IDX.items(): p['lower'][n]['score'] = float(arr[i])
    return out


def auroc(pos, neg):
    """Probability a random positive outranks a random negative (ties = 0.5)."""
    if not pos or not neg: return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = {}, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]: j += 1
        for k in range(i, j): ranks.setdefault(k, (i + j - 1) / 2 + 1)
        i = j
    rsum = sum(ranks[k] for k, (v, lab) in enumerate(allv) if lab == 1)
    return (rsum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def analyse(annotations, meta, model, field, thr=0.05):
    doc = {g: with_signal(json.loads((ROOT[model]/model/(g+'.json')).read_text(encoding='utf-8')), field) for g in annotations}
    old = ev.SCORE_MIN
    try:
        ev.SCORE_MIN = -1.0                     # keep every assigned prediction; signal lives in rec['score']
        with e9.with_hips():
            rows = e8.evaluate(annotations, doc, meta, thr)
    finally:
        ev.SCORE_MIN = old
    assigned = [r for r in rows if r['outcome'] in ('correct', 'opponent_swap', 'position_drift') and r['score'] is not None]
    res = dict(model=model, signal=field or 'score', assigned=len(assigned),
               auroc_correct=auroc([r['score'] for r in assigned if r['outcome'] == 'correct'], [r['score'] for r in assigned if r['outcome'] != 'correct']),
               auroc_not_swap=auroc([r['score'] for r in assigned if r['outcome'] != 'opponent_swap'], [r['score'] for r in assigned if r['outcome'] == 'opponent_swap']))
    scores = sorted(r['score'] for r in assigned)
    q3 = scores[int(.75 * len(scores))] if scores else None
    for name, cut in (('ge_0.8', 0.8), ('top_quartile', q3)):
        hi = [r for r in assigned if cut is not None and r['score'] >= cut]
        res[name] = dict(n=len(hi), cut=cut, correct=sum(r['outcome'] == 'correct' for r in hi) / len(hi) if hi else None,
                         swap=sum(r['outcome'] == 'opponent_swap' for r in hi) / len(hi) if hi else None,
                         drift=sum(r['outcome'] == 'position_drift' for r in hi) / len(hi) if hi else None)
    # occlusion detection: needs the signal of the same-named joint of the athlete's matched instance, for every reviewed GT joint
    occ_pos, occ_neg = [], []
    for g, review in annotations.items():
        pf = {f['source_frame_index']: f['people'] for f in doc[g]['frames']}
        for f in review['frames']:
            if f['review_status'] != 'complete' or f['shot_or_replay_transition'] is True: continue
            boxes = {a['athlete_id']: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for a in f['athletes']}
            preds = pf[f['source_frame_index']]; assign = ev.match_athletes(boxes, preds)
            for a in f['athletes']:
                k = assign.get(a['athlete_id'])
                if k is None: continue
                for n, p in a['keypoints'].items():
                    if p['occlusion'] not in ('L0', 'L1', 'L2', 'L3'): continue
                    v = 1 - preds[k]['lower'][n]['score']          # high = model thinks hidden/absent
                    (occ_pos if p['occlusion'] in ('L2', 'L3') else occ_neg).append(v)
    res['auroc_detect_L2L3'] = auroc(occ_pos, occ_neg)
    res['occlusion_joints'] = dict(L2L3=len(occ_pos), L0L1=len(occ_neg))
    return res


def run(annotations, meta, synthetic):
    out = dict(synthetic=synthetic, warning='SYNTHETIC annotations: not a result' if synthetic else None, analyses=[])
    for model, sig in SIGNALS.items():
        for name, field in sig.items():
            out['analyses'].append(analyse(annotations, meta, model, field))
    return out


def report(res):
    f = lambda v: '-' if v is None else f'{v:.3f}'
    lines = ['# v82 신뢰도 분석' + (' — **합성 주석(SYNTHETIC), 결과 아님**' if res['synthetic'] else ''), '',
             '| 모델 | 신호 | 대응 관절 | AUROC(정답) | AUROC(혼입 아님) | ≥0.8: 정답/혼입 | 상위25%: 정답/혼입 | AUROC(L2·L3 탐지) |',
             '| --- | --- | ---: | ---: | ---: | --- | --- | ---: |']
    for a in res['analyses']:
        lines.append(f"| {a['model']} | {a['signal']} | {a['assigned']} | {f(a['auroc_correct'])} | {f(a['auroc_not_swap'])} | "
                     f"{f(a['ge_0.8']['correct'])}/{f(a['ge_0.8']['swap'])} (n={a['ge_0.8']['n']}) | {f(a['top_quartile']['correct'])}/{f(a['top_quartile']['swap'])} | {f(a['auroc_detect_L2L3'])} |")
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--annotations', type=Path, default=Path('D:/Assign/JIUJITSU/data/annotations/eval_v79'))
    p.add_argument('--meta', type=Path, default=D/'segment_selection_v76/group_meta_v82.json')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--synthetic', action='store_true')
    a = p.parse_args()
    meta = {g: v for g, v in json.loads(a.meta.read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(a.annotations, 1).items() if any(f['review_status'] == 'complete' for f in r['frames'])}
    if not ann: raise SystemExit('No completed annotations found; nothing to evaluate')
    res = run(ann, meta, a.synthetic)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'confidence.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (a.output/'confidence.md').write_text(report(res), encoding='utf-8')
    print(report(res))
