"""v102 follow-up 4 scoring (.venv). EXPLORATORY: development data only (YouTube 25 groups 'dev', G71-G80 'holdout' - already used
as a test in v100 and as development in v101 -, Harmony4D HGR 'harmony'). G81-G88 (v101 frozen test) are never read.
Mask trackers are turned into athlete -> RTMW-instance links at each test keyframe with one rule fixed before scoring:
  link(a) = the instance whose box has the largest IoU with a's mask box, if IoU >= 0.5 (distinct; ties -> B dropped)
  (same rule v100 used for linking other models' instances to tracked boxes).
Methods: B0 GT-box link (reference, not deployable), B1 keyframe-only tracking, M101 (frozen v101: ①L legs; identity from ①T),
         SAM2 = v97/v100 ultralytics SAM 2.1-B two-object box-prompt track (sam2_box), DAM = DAM4SAM sam21pp-L, DAM-noDRM = same, DRM off.
Metrics: v88 accuracy @5% (hips/knees/ankles) and opponent mix-ups; identity per test keyframe x athlete vs the GT-oracle pair
         (v100 diagnosis rule): own / opponent / THIRD instance (other person or duplicate) / none.
Output: followup4_v102/score.json (+ printed table)."""
import collections
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v101_method as M

ROOT = HERE.parent.parent
D = ROOT/'data/derived/two_athlete'
F4 = D/'followup4_v102'
SAM2 = {'dev': D/'nolabel_v97/sam2_box/dev', 'harmony': D/'nolabel_v97/sam2_box/harmony', 'holdout': D/'followup2_v100/sam2_box/holdout'}
SUB = {'dev': 'dev', 'holdout': 'holdout', 'harmony': 'harmony'}


def mask_boxes(root, g):
    p = root/g/'track.json'
    if not p.exists(): return None
    return {r['frame']: {a: (r.get(a) or {}).get('box') for a in 'AB'} for r in json.loads(p.read_text(encoding='utf-8'))['rows']}


def link_from_boxes(ev, boxes, P):
    link = {}
    for a in 'AB':
        b = boxes.get(a) if boxes else None
        if b is None: link[a] = None; continue
        cand = [(ev.iou(b, q['box_xyxy']), j) for j, q in enumerate(P)]
        v, j = max(cand) if cand else (0, None); link[a] = j if v >= 0.5 else None
    if link['A'] is not None and link['A'] == link['B']: link['B'] = None
    return link


def link_from_masks(e9, lab, P, scale=1.0):
    """POST-HOC variant (added after seeing the box-IoU results, exploratory): link(a) = instance with the largest share of its
    confident body keypoints (17 COCO points, score >= 0.3) inside a's mask, if that share >= 0.5 (distinct)."""
    import numpy as np
    H, W = lab.shape; link = {}
    for a, bit in (('A', 1), ('B', 2)):
        m = (lab & bit) > 0
        if not m.any(): link[a] = None; continue
        best, bv = None, 0.0
        for j, q in enumerate(P):
            pts = [(x, y) for (x, y), sc in zip(q['xy'][:17], q['scores'][:17]) if sc >= 0.3]
            if not pts: continue
            inside = sum(m[min(H - 1, max(0, int(y))), min(W - 1, max(0, int(x)))] for x, y in pts) / len(pts)
            if inside > bv: best, bv = j, inside
        link[a] = best if bv >= 0.5 else None
    if link['A'] is not None and link['A'] == link['B']: link['B'] = None
    return link


def identity(T, f, P, link):
    orc = T.oracle_pair(f, P); out = []
    for a, o in (('A', 'B'), ('B', 'A')):
        if not any(x['athlete_id'] == a and x['body_box'] for x in f['athletes']): continue
        if link.get(a) is None: out.append('none')
        elif link.get(a) == orc.get(a): out.append('own')
        elif link.get(a) == orc.get(o): out.append('opponent')
        else: out.append('third')
    return out


def run(ds, exclude=()):
    import eval_v77 as ev, eval_v79 as e9, track_link_v90 as T, eval_v97_candidates as C
    data = M.load(ds); ann, rt, cfg, cats, _ = data
    if exclude: cfg = dict(cfg, groups=[g for g in cfg['groups'] if g not in exclude]); data = (ann, rt, cfg, cats, data[4])
    res, rows_by = M.run(ds, 1.0, 0.5, data)                 # B0, B1, ①L (= M101), ①T
    roots = {'SAM2': SAM2[ds], 'DAM': F4/'dam4sam'/SUB[ds], 'DAM-noDRM': F4/'nodrm'/SUB[ds]}
    roots_kp = {'DAM-kp': F4/'dam4sam'/SUB[ds], 'SAM2-kp': SAM2[ds]}
    outs = {n: {} for n in list(roots) + list(roots_kp)}; ident = collections.defaultdict(collections.Counter); missing_groups = collections.defaultdict(list)
    # identity of the baselines (links) - recomputed the same way as in M.run
    orig = T.step
    for g in cfg['groups']:
        fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
        pred = rt(g)
        dd = {f['frame']: f for f in json.loads((cfg['dense']/f'{g}.json').read_text(encoding='utf-8'))['frames']}
        keys = [k for k in sorted(fr) if k in dd and k in pred]
        with e9.with_hips():
            for k in keys[1:]:
                f, P = fr[k], pred[k]
                ident['B0'].update(identity(T, f, P, ev.match_athletes(C.boxes_of(f), P)))
                t = T.run_track(dd, keys, keys[0], k, fr[keys[0]], pred[keys[0]]); ident['B1'].update(identity(T, f, P, T.link_from_tracks(t, P)))
            for n, root in roots.items():
                mb = mask_boxes(root, g)
                if mb is None: missing_groups[n].append(g); continue
                for k in keys[1:]:
                    link = link_from_boxes(ev, mb.get(k), pred[k]); outs[n][(g, k)] = (pred[k], link)
                    ident[n].update(identity(T, fr[k], pred[k], link))
            for n, root in roots_kp.items():
                if not (root/g/'track.json').exists(): continue
                for k in keys[1:]:
                    p = root/g/f'kf_{k:05d}.png'
                    if not p.exists(): continue
                    lab = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    if n == 'SAM2-kp': lab = np.where(lab == 1, 1, np.where(lab == 2, 2, 0)).astype(np.uint8)   # v97 label map 1=A 2=B
                    link = link_from_masks(e9, lab, pred[k]); outs[n][(g, k)] = (pred[k], link)
                    ident[n].update(identity(T, fr[k], pred[k], link))
    # M101 identity (①T link of the frozen method) - re-run once-tracking with the frozen step
    feats_dir = data[4]
    for g in cfg['groups']:
        feats = {int(k): v for k, v in json.loads((feats_dir/f'{g}.json').read_text(encoding='utf-8')).items()}
        dd = {f['frame']: f for f in json.loads((cfg['dense']/f'{g}.json').read_text(encoding='utf-8'))['frames']}
        box2f = {tuple(round(v, 2) for v in p['box']): h for idx, fr_ in dd.items() for p, h in zip(fr_['people'], feats.get(idx, []))}
        lookup = lambda det, m=box2f: m.get(tuple(round(v, 2) for v in det['box'])) if det else None
        T.step = M.make_step(T, ev, 1.0, 0.5, lookup, {})
        try:
            with e9.with_hips():
                fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
                pred = rt(g); once, *_ = C.run_once(g, fr, pred, cfg)
                for k, o in once.items(): ident['M101'].update(identity(T, fr[k], pred[k], o['link']))
        finally:
            T.step = orig
    for n, o in outs.items():
        if not o: continue
        rows, kn, okk = C.score_method(ann, o, cats); rows_by[n] = rows; res[n] = C.summary(rows, kn, okk)
        res[n]['vs_B1'] = C.paired_boot(rows, rows_by['B1']); res[n]['vs_M101'] = C.paired_boot(rows, rows_by['①L'])
        res[n]['groups_missing'] = missing_groups[n]
    res['M101'] = res.pop('①L')
    idt = {n: dict(c, n=sum(c.values()), third_rate=c['third'] / sum(c.values()) if sum(c.values()) else None,
                   opp_rate=c['opponent'] / sum(c.values()) if sum(c.values()) else None) for n, c in ident.items()}
    return res, idt


def main():
    sys.stdout.reconfigure(encoding='utf-8'); out = {}
    excl = [a[len('--exclude='):] for a in sys.argv[1:] if a.startswith('--exclude=')]
    excl = excl[0].split(',') if excl else []
    for ds in [a for a in sys.argv[1:] if not a.startswith('--')] or ('holdout', 'dev', 'harmony'):
        res, idt = run(ds, excl); out[ds + (f'_excl_{"_".join(excl)}' if excl else '')] = dict(results=res, identity=idt, excluded=excl)
        print(f'== {ds}')
        for n in ('B0', 'B1', 'M101', '①T', 'SAM2', 'SAM2-kp', 'DAM', 'DAM-kp', 'DAM-noDRM'):
            if n not in res: continue
            s = res[n]; i = idt.get(n if n != '①T' else 'M101', {})
            print(f"{n:10s} acc={s['accuracy']:.3f} KA={s['knee_ankle']['accuracy']:.3f} opp={s['opponent']} miss={s['missing']} "
                  f"third={i.get('third')}/{i.get('n')} oppLink={i.get('opponent')} none={i.get('none')} vsB1={s.get('vs_B1')}", flush=True)
    prev = json.loads((F4/'score.json').read_text(encoding='utf-8')) if (F4/'score.json').exists() else {}
    prev.update(out)
    (F4/'score.json').write_text(json.dumps(prev, ensure_ascii=False, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()
