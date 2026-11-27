"""v80: run eval_v79 on the frozen model list (docs/eval_models_v80.md); each model reads its own prediction folder.
Main: rtmo_rtmw. Comparisons: rtmo_l, rtmo_dwpose, yolo11x_pose, vitpose_b, pmpose_s. Full-system crowd reference: bmp_v2.
Oracle diagnostics (after annotation): rtmw_gtbox, dwpose_gtbox + oracle_assignment mode."""
import argparse
import json
from pathlib import Path

import eval_v78 as e8
import eval_v79 as e9

D = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
MODELS = {'rtmo_rtmw': D/'eval_inference_v77', 'rtmo_l': D/'eval_inference_v77', 'rtmo_dwpose': D/'eval_inference_v77',
          'yolo11x_pose': D/'eval_inference_v77', 'vitpose_b': D/'eval_inference_v80', 'pmpose_s': D/'eval_inference_v80',
          'bmp_v2': D/'eval_inference_v80', 'rtmw_gtbox': D/'eval_inference_v77', 'dwpose_gtbox': D/'eval_inference_v77'}
FROZEN = ['rtmo_rtmw', 'rtmo_l', 'rtmo_dwpose', 'yolo11x_pose', 'vitpose_b', 'pmpose_s', 'bmp_v2']


def run(annotations, meta, models, synthetic):
    out = None
    for m in models:
        r = e9.run(annotations, MODELS[m], meta, [m], synthetic)
        if out is None: out = r
        else:
            out['models'].update(r['models']); out['knee_angle_2d'].update(r['knee_angle_2d'])
    out['model_list'] = 'docs/eval_models_v80.md'
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--annotations', type=Path, default=Path('D:/Assign/JIUJITSU/data/annotations/eval_v79'))
    p.add_argument('--meta', type=Path, default=D/'segment_selection_v76/group_meta_v82.json')
    p.add_argument('--models', nargs='+', default=FROZEN + ['rtmw_gtbox', 'dwpose_gtbox'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--synthetic', action='store_true')
    a = p.parse_args()
    meta = {g: v for g, v in json.loads(a.meta.read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = e8.load_slot(a.annotations, 1)
    if not ann: raise SystemExit('No saved annotations found; nothing to evaluate')
    res = run(ann, meta, a.models, a.synthetic)
    second = e8.load_slot(a.annotations, 2)
    res['agreement'] = {g: e9.agreement(ann[g], second[g]) for g in second if g in ann}
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (a.output/'results.md').write_text(e9.report(res), encoding='utf-8')
    print(e9.report(res))
