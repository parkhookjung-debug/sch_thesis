"""v87 full evaluation on all saved annotator-1 labels (complete frames only). Frozen models (eval_models_v80) + GT-box oracle
(_v87 files). Adds group-weighted (macro over groups) rates because groups have 3-10 complete frames.
Output: data/derived/two_athlete/eval_v87_results (results.json/.md, confidence.json/.md, group_weighted.json)."""
import json
from pathlib import Path
import random

import eval_v78 as e8
import eval_v79 as e9
import eval_v82_conf as c8

D = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
OUT = D/'eval_v87_results'
ROOTS = {'rtmo_rtmw': 'eval_inference_v77', 'rtmo_l': 'eval_inference_v77', 'rtmo_dwpose': 'eval_inference_v77', 'yolo11x_pose': 'eval_inference_v77',
         'vitpose_b': 'eval_inference_v80', 'pmpose_s': 'eval_inference_v80', 'bmp_v2': 'eval_inference_v80',
         'rtmw_gtbox_v87': 'eval_inference_v77', 'dwpose_gtbox_v87': 'eval_inference_v77'}


def group_weighted(rows, n_boot=2000, seed=0):
    by = {}
    for r in rows:
        if r['outcome'] == 'undecidable': continue
        by.setdefault(r['group'], []).append(r['outcome'] == 'correct')
    rates = {g: sum(v) / len(v) for g, v in by.items()}
    if not rates: return None
    gs = sorted(rates); rng = random.Random(seed); st = []
    for _ in range(n_boot):
        smp = [rng.choice(gs) for _ in gs]; st.append(sum(rates[g] for g in smp) / len(smp))
    st.sort()
    return dict(macro=sum(rates.values()) / len(rates), lo=st[int(.025 * len(st))], hi=st[int(.975 * len(st)) - 1], groups=len(rates))


def main():
    meta = {g: v for g, v in json.loads((D/'segment_selection_v76/group_meta_v82.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(Path('D:/Assign/JIUJITSU/data/annotations/eval_v79'), 1).items()
           if any(f['review_status'] == 'complete' for f in r['frames'])}
    res = None; gw = {}
    for m, root in ROOTS.items():
        r = e9.run(ann, D/root, meta, [m], synthetic=False)
        if res is None: res = r
        else: res['models'].update(r['models']); res['knee_angle_2d'].update(r['knee_angle_2d'])
        preds = {g: json.loads((D/root/m/(g + '.json')).read_text(encoding='utf-8')) for g in ann}
        for thr in (0.05, 0.10):
            rows = e9.evaluate(ann, preds, meta, thr)
            main_rows = [x for x in rows if x['condition'] != 'vicos_live_sparring']
            gw[f'{m}@{thr}'] = dict(all=group_weighted(rows), main25=group_weighted(main_rows),
                                    leg=group_weighted([x for x in rows if x['condition'] == 'leg_entanglement']),
                                    comparison=group_weighted([x for x in rows if x['condition'] == 'comparison']),
                                    vicos=group_weighted([x for x in rows if x['condition'] == 'vicos_live_sparring']))
    res['annotation'] = dict(frames_by_group={g: sum(f['review_status'] == 'complete' for f in r['frames']) for g, r in ann.items()},
                             annotator2_frames=0, note='single annotator; groups have unequal frame counts (3-10)')
    conf = c8.run(ann, meta, synthetic=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT/'results.md').write_text(e9.report(res), encoding='utf-8')
    (OUT/'group_weighted.json').write_text(json.dumps(gw, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT/'confidence.json').write_text(json.dumps(conf, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT/'confidence.md').write_text(c8.report(conf), encoding='utf-8')
    print('done', sum(res['annotation']['frames_by_group'].values()), 'frames')


if __name__ == '__main__':
    main()
