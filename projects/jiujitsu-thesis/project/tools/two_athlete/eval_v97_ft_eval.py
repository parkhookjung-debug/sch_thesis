"""v97 candidate D evaluation (.venv): fine-tuned ViTPose-B (25/50/100 % of the Harmony4D train crops) vs the original ViTPose-B
and the RTMW baseline, v88 rule (GT-box link, @0.05, hips/knees/ankles) on E2 = all 174 frames (v88 merged human labels),
and on the Harmony4D test 250 keyframes (pseudo-GT; knees+ankles primary). Paired group bootstrap x1000.
Output: data/derived/two_athlete/nolabel_v97/finetune_eval.json"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v78 as e8
import eval_v79 as e9
import eval_v92_warn as W
import box_fix_v88 as BF
import eval_v97_candidates as C

V97 = W.D/'nolabel_v97'
PCTS = (25, 50, 100)


def rows_of(ann, docs, meta):
    rows = e9.evaluate(ann, docs, meta, 0.05)
    rows10 = e9.evaluate(ann, docs, meta, 0.10)
    out = []
    for r, q in zip(rows, rows10):
        if r['outcome'] == 'undecidable': continue
        out.append(dict(r, frame=r['source_frame_index'], cat='ok', correct10=q['outcome'] == 'correct'))
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    res = {}
    for ds in ('dev', 'harmony'):
        if ds == 'dev':
            meta = {g: v for g, v in json.loads((W.D/'segment_selection_v76/group_meta_v82.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
            ann = {g: r for g, r in e8.load_slot(BF.MERGED, 1).items() if any(f['review_status'] == 'complete' for f in r['frames'])}
            roots = {'rtmo_rtmw': W.D/'eval_inference_v77/rtmo_rtmw', 'vitpose_b': W.D/'eval_inference_v80/vitpose_b'}
        else:
            ann = e8.load_slot(W.D/'harmony_external_v82/annotations', 1); meta = {g: dict(condition='harmony') for g in ann}
            roots = {'rtmo_rtmw': W.D/'eval_inference_h82/rtmo_rtmw', 'vitpose_b': W.D/'eval_inference_h82/vitpose_b'}
        for p in PCTS:
            d = V97/'finetune'/f'infer_{p}'/ds
            if d.exists() and len(list(d.glob('*.json'))) >= len(ann): roots[f'vitpose_ft{p}'] = d
        R = {m: rows_of(ann, {g: json.loads((r/f'{g}.json').read_text(encoding='utf-8')) for g in ann}, meta) for m, r in roots.items()}
        out = {}
        for m, rows in R.items():
            s = C.summary(rows, [], [])
            out[m] = dict(summary=s, vs_vitpose_b=C.paired_boot(rows, R['vitpose_b']), vs_rtmw=C.paired_boot(rows, R['rtmo_rtmw']),
                          vs_vitpose_b_knee_ankle=C.paired_boot(rows, R['vitpose_b'], ka=True))
            print(ds, m, f"acc={s['accuracy']:.3f} acc10={s['acc10']:.3f} opp={s['opponent']} KA={s['knee_ankle']['accuracy']:.3f}", out[m]['vs_vitpose_b'])
        res[ds] = out
    for p in PCTS:
        f = V97/'finetune'/f'train_{p}.json'
        if f.exists(): res.setdefault('training', {})[p] = {k: v for k, v in json.loads(f.read_text(encoding='utf-8')).items() if k != 'log'}
    (V97/'finetune_eval.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()
