"""v91: score the same predictions with the STANDARD metric (COCO-style OKS / AP) and compare with the ownership protocol.
Data: v88 merged annotations (174 frames), 7 frozen models + RTMW GT-box oracle, hips/knees/ankles only.
- GT instance = an identifiable athlete with >=1 joint at L0-L2 with xy (L3/no xy = COCO v=0, ignored).
- OKS (COCO): sum_i exp(-d_i^2 / (2 s^2 k_i^2)) / #labelled, k_i = 2*sigma_i (COCO sigmas: hip .107, knee .087, ankle .089),
  s^2 = object area; we use the GT body-box area (COCO uses mask area, ~half a box) -> also report area x0.5 (stricter).
  Keypoints are matched by NAME (left_knee to left_knee), as COCO does.
- AP: COCO-style greedy matching by detection score per frame, OKS thresholds .50:.05:.95, 101-point interpolation.
  Predictions whose box overlaps no athlete box (IoU < 0.1) are ignored (background people are not annotated).
- Hidden swaps: for each athlete, the instance linked by the ownership protocol (GT-box IoU, as in v88) is scored with OKS;
  among athletes whose instance passes OKS >= 0.5 / 0.75 we count joints that the ownership protocol calls opponent_swap.
Output: data/derived/two_athlete/eval_v91_oks/results.json + results.md"""
import collections
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import eval_v87 as E
import box_fix_v88 as BF

D = E.D
OUT = D/'eval_v91_oks'
SIGMA = {'left_hip': .107, 'right_hip': .107, 'left_knee': .087, 'right_knee': .087, 'left_ankle': .089, 'right_ankle': .089}
MODELS = {'rtmo_rtmw': 'eval_inference_v77', 'vitpose_b': 'eval_inference_v80', 'pmpose_s': 'eval_inference_v80', 'rtmo_l': 'eval_inference_v77',
          'bmp_v2': 'eval_inference_v80', 'rtmo_dwpose': 'eval_inference_v77', 'yolo11x_pose': 'eval_inference_v77', 'rtmw_gtbox_v88b': 'eval_inference_v77'}
NAMES = {'rtmo_rtmw': 'RTMW (주)', 'vitpose_b': 'ViTPose-B', 'pmpose_s': 'PMPose-S', 'rtmo_l': 'RTMO-L', 'bmp_v2': 'BMPv2', 'rtmo_dwpose': 'DWPose-L',
         'yolo11x_pose': 'YOLO11x', 'rtmw_gtbox_v88b': '진단: RTMW+정답 박스'}
THR = [0.5 + 0.05 * i for i in range(10)]


def gt_instances(frame):
    out = {}
    for a in frame['athletes']:
        if a['identity_visibility'] != 'identifiable' or not a['body_box']: continue
        kp = {n: p['xy'] for n, p in a['keypoints'].items() if p['occlusion'] in ('L0', 'L1', 'L2') and p['xy']}
        if kp: out[a['athlete_id']] = dict(box=a['body_box'], kp=kp)
    return out


def area(box): return max(1.0, (box[2] - box[0]) * (box[3] - box[1]))


def oks(gt, pred, area_scale):
    s2 = area(gt['box']) * area_scale; tot = 0.0
    for n, xy in gt['kp'].items():
        p = pred['lower'].get(n)
        if p is None or p['score'] < ev.SCORE_MIN: continue        # missing keypoint contributes 0
        k = 2 * SIGMA[n]; tot += math.exp(-ev.dist(xy, p['xy']) ** 2 / (2 * s2 * k * k))
    return tot / len(gt['kp'])


def inst_score(p):
    """Ranking score: detector score; models without one (None) use the mean lower-body keypoint score."""
    s = p.get('detector_score')
    if s is None:
        v = [q['score'] for q in p['lower'].values() if q.get('score') is not None]
        s = sum(v) / len(v) if v else 0.0
    return float(s)


def evaluate_ap(frames, preds, area_scale):
    """COCO-style AP over all frames; returns dict(AP, AP50, AP75, mean_matched_oks)."""
    per_thr = {t: [] for t in THR}; n_gt = 0; matched_oks = []
    for key, gts in frames.items():
        P = [p for p in preds.get(key, []) if any(ev.iou(p['box_xyxy'], g['box']) >= 0.1 for g in gts.values())]
        P = sorted(P, key=lambda p: -inst_score(p)); n_gt += len(gts)
        O = [[oks(g, p, area_scale) for g in gts.values()] for p in P]
        for t in THR:
            used = set()
            for i, p in enumerate(P):
                best, bj = t, None
                for j in range(len(gts)):
                    if j not in used and O[i][j] >= best: best, bj = O[i][j], j
                if bj is not None: used.add(bj)
                per_thr[t].append((inst_score(p), bj is not None))
                if t == 0.5 and bj is not None: matched_oks.append(O[i][bj])
    aps = {}
    for t, recs in per_thr.items():
        recs.sort(key=lambda r: -r[0]); tp = fp = 0; prec, rec = [], []
        for _, ok in recs:
            tp += ok; fp += not ok; prec.append(tp / (tp + fp)); rec.append(tp / n_gt)
        for i in range(len(prec) - 2, -1, -1): prec[i] = max(prec[i], prec[i + 1])
        pts = []
        for r in [i / 100 for i in range(101)]:
            idx = next((i for i, x in enumerate(rec) if x >= r), None); pts.append(prec[idx] if idx is not None else 0.0)
        aps[t] = sum(pts) / len(pts)
    return dict(AP=sum(aps.values()) / len(aps), AP50=aps[0.5], AP75=aps[THR[5]], n_gt=n_gt,
                mean_matched_oks_at50=sum(matched_oks) / len(matched_oks) if matched_oks else None)


def hidden_swaps(ann, preds, meta, area_scale):
    """Athletes whose ownership-protocol instance passes OKS thresholds, and the opponent swaps inside them."""
    rows = e9.evaluate(ann, {g: {'frames': [dict(source_frame_index=k[1], people=v) for k, v in preds.items() if k[0] == g]} for g in ann}, meta, 0.05)
    by = collections.defaultdict(list)
    for r in rows:
        if r['outcome'] != 'undecidable': by[(r['group'], r['source_frame_index'], r['athlete'])].append(r['outcome'])
    out = {t: dict(athletes=0, athletes_with_swap=0, joints=0, swap_joints=0) for t in (0.5, 0.75)}
    for (g, i, aid), outs in by.items():
        f = next(x for x in ann[g]['frames'] if x['source_frame_index'] == i)
        gts = gt_instances(f)
        if aid not in gts: continue
        boxes = {a['athlete_id']: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for a in f['athletes']}
        link = ev.match_athletes(boxes, preds[(g, i)])
        k = link.get(aid)
        if k is None: continue
        o = oks(gts[aid], preds[(g, i)][k], area_scale)
        for t in out:
            if o >= t:
                c = out[t]; c['athletes'] += 1; c['athletes_with_swap'] += 'opponent_swap' in outs
                c['joints'] += len(outs); c['swap_joints'] += outs.count('opponent_swap')
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    meta = {g: v for g, v in json.loads((D/'segment_selection_v76/group_meta_v82.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(BF.MERGED, 1).items() if any(f['review_status'] == 'complete' for f in r['frames'])}
    frames = {(g, f['source_frame_index']): gt_instances(f) for g, r in ann.items() for f in r['frames']
              if f['review_status'] == 'complete' and f['shot_or_replay_transition'] is not True}
    frames = {k: v for k, v in frames.items() if v}
    v88 = json.loads((D/'eval_v88_results/results.json').read_text(encoding='utf-8'))['models']
    res = {}
    with e9.with_hips():
        for m, root in MODELS.items():
            preds = {}
            for g in ann:
                doc = e9.add_hips(json.loads((D/root/m/f'{g}.json').read_text(encoding='utf-8')))
                for f in doc['frames']: preds[(g, f['source_frame_index'])] = f['people']
            r = dict(own=v88[m]['auto@0.05']['ownership_position_rate'], position_only=v88[m]['auto@0.05']['position_only_rate'])
            for sc in (1.0, 0.5):
                r[f'area{sc}'] = evaluate_ap(frames, preds, sc) | dict(hidden=hidden_swaps(ann, preds, meta, sc))
            res[m] = r
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    L = ['# v91 표준 지표(OKS/AP)와 소유권 평가 비교', '', '고관절·무릎·발목 6점, 174장(v88 병합 주석). OKS 면적 = 정답 몸 박스 면적(괄호: ×0.5, 더 엄격).', '',
         '| 모델 | AP (OKS .50:.95) | AP50 | AP75 | 위치만 @0.05·s | 선수+위치 @0.05·s |', '| --- | ---: | ---: | ---: | ---: | ---: |']
    for m, r in res.items():
        a, b = r['area1.0'], r['area0.5']
        L.append(f"| {NAMES[m]} | {a['AP']:.3f} ({b['AP']:.3f}) | {a['AP50']:.3f} ({b['AP50']:.3f}) | {a['AP75']:.3f} ({b['AP75']:.3f}) | {r['position_only']:.3f} | {r['own']:.3f} |")
    L += ['', 'OKS로는 "맞았다"고 판정된 선수 인스턴스 안에 숨은 상대 관절 (소유권 규약의 인스턴스 연결 기준, 면적 ×1.0 / ×0.5):', '',
          '| 모델 | OKS ≥0.5 통과 선수 | 그중 상대 관절 포함 | 통과 선수의 관절 중 상대 관절 | OKS ≥0.75 통과 선수 | 그중 상대 관절 포함 |', '| --- | ---: | ---: | ---: | ---: | ---: |']
    for m, r in res.items():
        for sc in ('1.0', '0.5'):
            h = r[f'area{sc}']['hidden']; a5, a7 = h[0.5], h[0.75]
            L.append(f"| {NAMES[m]} (×{sc}) | {a5['athletes']} | {a5['athletes_with_swap']} ({a5['athletes_with_swap'] / max(1, a5['athletes']):.1%}) | "
                     f"{a5['swap_joints']}/{a5['joints']} ({a5['swap_joints'] / max(1, a5['joints']):.1%}) | {a7['athletes']} | {a7['athletes_with_swap']} ({a7['athletes_with_swap'] / max(1, a7['athletes']):.1%}) |")
    (OUT/'results.md').write_text('\n'.join(L) + '\n', encoding='utf-8'); print('\n'.join(L))


if __name__ == '__main__':
    main()
