"""v106 scoring (.venv; rules docs/followup7_protocol_v106.md, frozen first): B1, M101, plan A (v103 D-E1), A+B (v105 AB-t),
"2번안" (manual first-frame pick simulated with the pick-frame human boxes + DAM4SAM + plan A); B0 reference.
Reports accuracy, knee/ankle, opponent, missing, pick-failure groups, third-instance rate (mask boxes, v102 box rule).
Criteria: G71-G80 acc > 0.450 and B1-paired lower > 0; G71-G80 third <= 14/100; dev-25 B1-paired lower > 0. Output followup7_v106/score.json"""
import collections
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v101_method as M
import eval_v102_score as S
import eval_v103_score as V3
import eval_v105_score as V5

D = M.D
F7 = D/'followup7_v106'
SRC = {'A': D/'followup5_v103/D', 'A+B': D/'followup6_v105/pose/AB-t', '2번안': F7/'pose/D'}
MASKDIR = {'A': D/'followup4_v102/dam4sam', 'A+B': D/'followup6_v105/masks/AB-t', '2번안': F7/'dam4sam'}


def run(ds, data):
    import eval_v77 as ev, eval_v79 as e9, track_link_v90 as T, eval_v97_candidates as C
    ann, rt, cfg, cats, _ = data
    res, rows_by = M.run(ds, 1.0, 0.5, data)
    base_keys = {(r['group'], r['frame']) for r in rows_by['B1']}
    out = {}
    for name, root in SRC.items():
        o = {}; ident = collections.Counter(); pickfail = []
        for g in cfg['groups']:
            p = root/ds/f'{g}.json'
            if not p.exists(): continue
            tj = MASKDIR[name]/ds/g/'track.json'
            if tj.exists() and len(json.loads(tj.read_text(encoding='utf-8')).get('athletes', 'AB')) < 2: pickfail.append(g)
            fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
            pred = rt(g)
            for k, rec in json.loads(p.read_text(encoding='utf-8'))['frames'].items():
                k = int(k)
                if (g, k) not in base_keys: continue
                o[(g, k)] = ([V3.inst(rec.get('A'), False), V3.inst(rec.get('B'), False)], {'A': 0, 'B': 1})
                mp = MASKDIR[name]/ds/g/f'kf_{k:05d}.png'
                if mp.exists():
                    with e9.with_hips():
                        link = S.link_from_boxes(ev, {a: V5.mask_box(mp, a) for a in 'AB'}, pred[k])
                        ident.update(S.identity(T, fr[k], pred[k], link))
        rows, kn, okk = C.score_method(ann, o, cats); s = C.summary(rows, kn, okk)
        s['vs_B1'] = C.paired_boot(rows, rows_by['B1']); s['vs_M101'] = C.paired_boot(rows, rows_by['①L'])
        n = sum(ident.values()); s['identity_maskbox'] = dict(ident, n=n); s['pick_fail_groups'] = pickfail; s['frames_scored'] = len(o)
        rows_by[name] = rows; out[name] = s
    out['2번안']['vs_A'] = C.paired_boot(rows_by['2번안'], rows_by['A'])
    for n in ('B0', 'B1', '①L'): out[n if n != '①L' else 'M101'] = res[n]
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8'); allres = {}
    for ds in ('holdout', 'dev', 'harmony'):
        r = run(ds, M.load(ds)); allres[ds] = r
        print('==', ds)
        for n in ('B0', 'B1', 'M101', 'A', 'A+B', '2번안'):
            s = r[n]; v = s.get('vs_B1'); i = s.get('identity_maskbox')
            print(f"{n:6s} acc={s['accuracy']:.3f} KA={s['knee_ankle']['accuracy']:.3f} opp={s['opponent']} miss={s['missing']} "
                  + (f"vsB1={v['acc_diff'][0]*100:+.1f}..{v['acc_diff'][1]*100:+.1f} " if v else '')
                  + (f"vsA={s['vs_A']['acc_diff'][0]*100:+.1f}..{s['vs_A']['acc_diff'][1]*100:+.1f} " if 'vs_A' in s else '')
                  + (f"third={i.get('third', 0)}/{i['n']} pickfail={s['pick_fail_groups']}" if i else ''), flush=True)
    h, d = allres['holdout']['2번안'], allres['dev']['2번안']
    c1 = h['accuracy'] > 0.450 and h['vs_B1']['acc_diff'][0] > 0
    c2 = h['identity_maskbox'].get('third', 0) <= 14
    c3 = d['vs_B1']['acc_diff'][0] > 0
    allres['_verdict'] = dict(c1_holdout_acc_and_lower=c1, c2_third_le_14=c2, c3_dev_lower=c3, verdict='새 독립 시험 후보' if c1 and c2 and c3 else '후보 아님')
    (F7/'score.json').write_text(json.dumps(allres, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    print(allres['_verdict'])


if __name__ == '__main__':
    main()
