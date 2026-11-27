"""v90 diagnostic: where do RTMW opponent swaps come from? (no new inference; v88 merged annotations, @0.05)
Per athlete-frame with judged joints, score every predicted instance as that athlete's instance and classify:
- ok: auto-linked instance has no opponent swap
- relink_fixable: auto instance has swaps, but another single instance has none and >= as many correct
  (whole-instance linking error: the right person was detected, linked to the wrong athlete)
  - label_swap: that better instance is exactly the one auto linked to the OTHER athlete
- mixed: every instance has swaps (legs of both athletes inside one instance) or none helps
Output: data/derived/two_athlete/link_diag_v90/summary.json (+ per-row csv)."""
import collections
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import box_fix_v88 as BF

D = HERE.parent.parent/'data/derived/two_athlete'
OUT = D/'link_diag_v90'


def per_instance(frame, preds, aid, auto):
    """{instance index or None: (correct, swap, drift, missing)} for athlete aid, other athlete keeps its auto link."""
    other = 'B' if aid == 'A' else 'A'; res = {}
    orig = ev.match_athletes
    try:
        for k in [None] + list(range(len(preds))):
            ev.match_athletes = lambda boxes, p, k=k: {aid: k, other: auto.get(other)}
            rows = [r for r in ev.score_frame(frame, preds, 0.05) if r['athlete'] == aid and r['outcome'] != 'undecidable']
            c = collections.Counter(r['outcome'] for r in rows)
            res[k] = (c['correct'], c['opponent_swap'], c['position_drift'], c['missing'], len(rows))
    finally:
        ev.match_athletes = orig
    return res


def main(model='rtmo_rtmw'):
  with e9.with_hips():
    return _main(model)


def _main(model):
    meta = {g: v for g, v in json.loads((D/'segment_selection_v76/group_meta_v82.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(BF.MERGED, 1).items() if any(f['review_status'] == 'complete' for f in r['frames'])}
    rows, cat_joints, cat_af = [], collections.Counter(), collections.Counter()
    for g, review in ann.items():
        pf = {f['source_frame_index']: f['people'] for f in e9.add_hips(json.loads((D/'eval_inference_v77'/model/f'{g}.json').read_text(encoding='utf-8')))['frames']}
        for f in review['frames']:
            if f['review_status'] != 'complete' or f['shot_or_replay_transition'] is True: continue
            preds = pf[f['source_frame_index']]
            boxes = {a['athlete_id']: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for a in f['athletes']}
            auto = ev.match_athletes(boxes, preds)
            for aid in 'AB':
                if boxes[aid] is None: continue
                inst = per_instance(f, preds, aid, auto)
                a = inst[auto.get(aid)]
                if a[4] == 0: continue
                best_k, best = max(((k, v) for k, v in inst.items() if k is not None), key=lambda kv: (kv[1][0], -kv[1][1]), default=(None, None))
                if a[1] == 0: cat = 'ok'
                elif best is not None and best[1] == 0 and best[0] >= a[0] and best_k != auto.get(aid):
                    cat = 'relink_fixable'
                    if best_k is not None and best_k == auto.get('B' if aid == 'A' else 'A'): cat = 'relink_fixable_label_swap'
                else: cat = 'mixed'
                cat_af[cat] += 1; cat_joints[cat] += a[1]
                rows.append(dict(group=g, frame=f['source_frame_index'], athlete=aid, condition=meta[g]['condition'], category=cat,
                                 auto_instance=auto.get(aid), best_instance=best_k, n_instances=len(preds),
                                 auto_correct=a[0], auto_swap=a[1], judged=a[4], best_correct=best[0] if best else None, best_swap=best[1] if best else None))
    OUT.mkdir(parents=True, exist_ok=True)
    s = dict(model=model, athlete_frames=dict(cat_af), swap_joints=dict(cat_joints), total_swaps=sum(cat_joints.values()))
    (OUT/'summary.json').write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding='utf-8')
    with (OUT/'rows.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(s, ensure_ascii=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
