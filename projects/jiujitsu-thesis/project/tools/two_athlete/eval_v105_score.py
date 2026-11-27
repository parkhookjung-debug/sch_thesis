"""v105 scoring (.venv; rules docs/followup6_protocol_v105.md, frozen first). Side by side: B1, M101, plan A (v103 D-E1), A+B (AB-t, AB-all),
B0 for reference, on dev 25 groups / G71-G80 / Harmony4D (check). Also: missing joints, re-segmentation counts and the third-instance
rate of the (new) mask boxes by the v102 box rule (reference). Output followup6_v105/score.json"""
import collections
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v101_method as M
import eval_v102_score as S
import eval_v103_score as V3

D = M.D
F6 = D/'followup6_v105'
SRC = {'A': D/'followup5_v103/D', 'AB-t': F6/'pose/AB-t', 'AB-all': F6/'pose/AB-all'}
MASKDIR = {'A': D/'followup4_v102/dam4sam', 'AB-t': F6/'masks/AB-t', 'AB-all': F6/'masks/AB-all'}
PACK = {'dev': D/'eval_keyframes_v79/packets', 'holdout': D/'holdout_v96/packets', 'harmony': D/'eval_keyframes_h82/packets'}


def mask_box(p, a):
    lab = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if lab is None: return None
    ys, xs = np.nonzero((lab & (1 if a == 'A' else 2)) > 0)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)] if len(xs) else None


def run(ds, data):
    import eval_v77 as ev, eval_v79 as e9, track_link_v90 as T, eval_v97_candidates as C
    ann, rt, cfg, cats, _ = data
    res, rows_by = M.run(ds, 1.0, 0.5, data)
    base_keys = {(r['group'], r['frame']) for r in rows_by['B1']}
    out = {}
    for name, root in SRC.items():
        o = {}; ident = collections.Counter()
        for g in cfg['groups']:
            p = root/ds/f'{g}.json'
            if not p.exists(): continue
            fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
            pred = rt(g)
            for k, rec in json.loads(p.read_text(encoding='utf-8'))['frames'].items():
                k = int(k)
                if (g, k) not in base_keys: continue
                o[(g, k)] = ([V3.inst(rec.get('A'), False), V3.inst(rec.get('B'), False)], {'A': 0, 'B': 1})
                mp = MASKDIR[name]/ds/g/f'kf_{k:05d}.png'
                if mp.exists():
                    with e9.with_hips():
                        link = S.link_from_boxes(ev, {a: mask_box(mp, a) for a in 'AB'}, pred[k])
                        ident.update(S.identity(T, fr[k], pred[k], link))
        rows, kn, okk = C.score_method(ann, o, cats); s = C.summary(rows, kn, okk)
        s['vs_B1'] = C.paired_boot(rows, rows_by['B1']); s['vs_M101'] = C.paired_boot(rows, rows_by['①L'])
        n = sum(ident.values()); s['identity_maskbox'] = dict(ident, n=n, third_rate=ident['third'] / n if n else None)
        rows_by[name] = rows; out[name] = s
    out['AB-t']['vs_A'] = C.paired_boot(rows_by['AB-t'], rows_by['A']); out['AB-all']['vs_A'] = C.paired_boot(rows_by['AB-all'], rows_by['A'])
    for n in ('B0', 'B1', '①L'): out[n if n != '①L' else 'M101'] = res[n]
    return out


def reseg_counts():
    c = {}
    for v in ('AB-t', 'AB-all'):
        cnt = collections.Counter()
        for p in (F6/'masks'/v).glob('*/*/reseg.json'):
            for x in json.loads(p.read_text(encoding='utf-8'))['log']: cnt[x['action'] + ('' if x['action'] != 'resegmented' else ':' + x['reason'])] += 1
        c[v] = dict(cnt)
    return c


def main():
    sys.stdout.reconfigure(encoding='utf-8'); allres = {}
    for ds in ('dev', 'holdout', 'harmony'):
        r = run(ds, M.load(ds)); allres[ds] = r
        print('==', ds)
        for n in ('B0', 'B1', 'M101', 'A', 'AB-t', 'AB-all'):
            s = r[n]; v = s.get('vs_B1'); i = s.get('identity_maskbox')
            print(f"{n:7s} acc={s['accuracy']:.3f} KA={s['knee_ankle']['accuracy']:.3f} opp={s['opponent']} miss={s['missing']} "
                  + (f"vsB1={v['acc_diff'][0]*100:+.1f}..{v['acc_diff'][1]*100:+.1f} " if v else '')
                  + (f"vsA={s['vs_A']['acc_diff'][0]*100:+.1f}..{s['vs_A']['acc_diff'][1]*100:+.1f} " if 'vs_A' in s else '')
                  + (f"third={i['third']}/{i['n']}" if i else ''), flush=True)
    sel = {n: float(np.mean([allres['dev'][n]['accuracy'], allres['holdout'][n]['accuracy']])) for n in ('AB-t', 'AB-all')}
    best = max(sel, key=sel.get)
    c1 = allres['dev'][best]['vs_B1']['acc_diff'][0] > 0; c2 = allres['holdout'][best]['accuracy'] > allres['holdout']['B1']['accuracy']
    allres['_selection'] = dict(mean_dev_holdout=sel, chosen=best, crit_dev_lower_gt0=c1, crit_holdout_gt_B1=c2,
                                verdict='새 독립 시험 후보' if c1 and c2 else '후보 아님', reseg=reseg_counts())
    (F6/'score.json').write_text(json.dumps(allres, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    print(allres['_selection'])


if __name__ == '__main__':
    main()
