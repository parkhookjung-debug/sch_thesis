"""v103 plan A scoring (.venv; rules docs/followup5_protocol_v103.md). Variants D-E1, D-E2, S-E1, S-E2 vs B0 / B1 / M101 on the
development data (dev 25 groups, G71-G80, Harmony4D HGR check). Same v88 scorer (C.score_method). Output followup5_v103/score.json"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v101_method as M

F5 = M.D/'followup5_v103'
LOWER = ('left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle')


def inst(rec, use_fallback):
    if rec is None or rec['mode'] == 'none' or (rec['mode'] == 'fallback_box' and not use_fallback):
        return dict(box_xyxy=[0, 0, 1, 1], xy=[], scores=[], lower={n: dict(xy=[0.0, 0.0], score=0.0) for n in LOWER})
    return dict(box_xyxy=rec['box_xyxy'], xy=rec['xy'], scores=rec['scores'], lower=rec['lower'])


def run(ds, data):
    import eval_v97_candidates as C
    ann, rt, cfg, cats, _ = data
    res, rows_by = M.run(ds, 1.0, 0.5, data)
    out = {}
    for src in 'DS':
        for e, fb in (('E1', False), ('E2', True)):
            o = {}
            for g in cfg['groups']:
                p = F5/src/ds/f'{g}.json'
                if not p.exists(): continue
                fr = {f['source_frame_index'] for f in ann[g]['frames'] if f['review_status'] == 'complete'}
                for k, rec in json.loads(p.read_text(encoding='utf-8'))['frames'].items():
                    k = int(k)
                    if k not in fr: continue
                    o[(g, k)] = ([inst(rec.get('A'), fb), inst(rec.get('B'), fb)], {'A': 0, 'B': 1})
            # keep exactly the keyframes the baselines score
            base_keys = {(r['group'], r['frame']) for r in rows_by['B1']}
            o = {key: v for key, v in o.items() if key in base_keys}
            rows, kn, okk = C.score_method(ann, o, cats); name = f'{src}-{e}'
            s = C.summary(rows, kn, okk); s['vs_B1'] = C.paired_boot(rows, rows_by['B1']); s['vs_M101'] = C.paired_boot(rows, rows_by['①L'])
            s['frames_scored'] = len(o); out[name] = s
    for n in ('B0', 'B1', '①L'): out[n if n != '①L' else 'M101'] = res[n]
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8'); allres = {}
    for ds in ('dev', 'holdout', 'harmony'):
        r = run(ds, M.load(ds)); allres[ds] = r
        print('==', ds)
        for n in ('B0', 'B1', 'M101', 'D-E1', 'D-E2', 'S-E1', 'S-E2'):
            s = r[n]; v = s.get('vs_B1')
            print(f"{n:6s} acc={s['accuracy']:.3f} KA={s['knee_ankle']['accuracy']:.3f} opp={s['opponent']} miss={s['missing']} n={s['n']} "
                  + (f"vsB1={v['acc_diff'][0]*100:+.1f}..{v['acc_diff'][1]*100:+.1f}" if v else '') + (f" vsM101={s['vs_M101']['acc_diff'][0]*100:+.1f}..{s['vs_M101']['acc_diff'][1]*100:+.1f}" if 'vs_M101' in s else ''), flush=True)
    sel = {n: float(np.mean([allres['dev'][n]['accuracy'], allres['holdout'][n]['accuracy']])) for n in ('D-E1', 'D-E2', 'S-E1', 'S-E2')}
    best = max(sel, key=sel.get)
    crit1 = allres['dev'][best]['vs_B1']['acc_diff'][0] > 0; crit2 = allres['holdout'][best]['accuracy'] > allres['holdout']['B1']['accuracy']
    verdict = '새 독립 시험 후보' if crit1 and crit2 else '후보 아님'
    allres['_selection'] = dict(mean_dev_holdout=sel, chosen=best, crit_dev_lower_gt0=crit1, crit_holdout_gt_B1=crit2, verdict=verdict)
    (F5/'score.json').write_text(json.dumps(allres, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    print(allres['_selection'])


if __name__ == '__main__':
    main()
