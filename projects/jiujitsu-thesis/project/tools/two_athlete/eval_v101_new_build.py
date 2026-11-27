"""v101 new independent set (G81-G88): build the ownership-judging material. No ground truth exists; nothing here is scored.
  cands : pick-frame RTMO/RTMW instances -> holdout_v101/judge/pick_candidates.json (numbered boxes the user clicks as A / B)
  items : needs the user's picks (data/annotations/judge_v101/picks.json). The one-time pick replaces click_pair (the GT-based
          simulated click used on the development data); then
            B1   = pick once, track keyframe-to-keyframe only (v90 keyonly)
            M101 = frozen v101 method (dense tracking + leg reassignment + torso colour W=1.0 + two-athlete cue P=0.5)
          are run and every predicted lower-body joint (hips/knees/ankles, score >= 0.3) on the 5 test keyframes becomes a claim
          (method, group, frame, athlete, joint). Identical points are merged into one item, items are shuffled (seed 101) and
          written WITHOUT method/athlete to judge/items.json; the claims go to judge/key.json (not served to the judging page).
          Method outputs themselves are kept in judge/outputs.json (not inspected before judging).
Usage: eval_v101_new_build.py cands | items"""
import json
import os
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v101_method as M

ROOT = HERE.parent.parent
D = ROOT/'data/derived/two_athlete'
H = D/'holdout_v101'
J = Path(os.environ.get('JUDGE_V101_ITEMS', H/'judge'))                       # env overrides only for tool self-tests
STORE = Path(os.environ.get('JUDGE_V101_STORE', ROOT/'data/annotations/judge_v101'))
W, P = 1.0, 0.5
JOINTS = {'left_hip': '엉덩이(골반 옆)', 'right_hip': '엉덩이(골반 옆)', 'left_knee': '무릎', 'right_knee': '무릎', 'left_ankle': '발목', 'right_ankle': '발목'}
SCORE_MIN = 0.3


def groups():
    return sorted(p.name for p in (H/'packets').iterdir() if (H/'dense'/f'{p.name}.json').exists())


def preds(g):
    import eval_v79 as e9
    doc = e9.add_hips(json.loads((H/'inference/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')))
    return {f['source_frame_index']: f['people'] for f in doc['frames']}


def keys_of(g):
    man = json.loads((H/'packets'/g/'manifest.json').read_text(encoding='utf-8'))
    return [im['source_frame_index'] for im in man['images']]


def cands():
    J.mkdir(parents=True, exist_ok=True); out = {}
    for g in groups():
        k0 = keys_of(g)[0]; out[g] = dict(frame=k0, boxes=[[round(v, 1) for v in p['box_xyxy']] for p in preds(g)[k0]])
    (J/'pick_candidates.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print({g: len(v['boxes']) for g, v in out.items()})


def run_methods(picks):
    """Returns {method: {(g, k): {'A': lower|None, 'B': lower|None}}}."""
    import eval_v77 as ev, eval_v79 as e9, track_link_v90 as T, eval_v97_candidates as C
    cfg = dict(dense=H/'dense', dense_rtmw=H/'dense_rtmw')
    orig_step, orig_click = T.step, T.click_pair
    res = {'B1': {}, 'M101': {}}
    for g in groups():
        pk = picks.get(g)
        if pk is None: print(g, 'no pick, skipped'); continue
        pair = {'A': pk['A'], 'B': pk['B']}
        pred = preds(g); keys = keys_of(g); fr = {k: dict(source_frame_index=k, athletes=[]) for k in keys}
        dd = {f['frame']: f for f in json.loads((H/'dense'/f'{g}.json').read_text(encoding='utf-8'))['frames']}
        feats = {int(k): v for k, v in json.loads((D/'followup3_v101/appearance/new'/f'{g}.json').read_text(encoding='utf-8')).items()}
        box2f = {tuple(round(v, 2) for v in p['box']): h for idx, fr_ in dd.items() for p, h in zip(fr_['people'], feats.get(idx, []))}
        lookup = lambda det, m=box2f: m.get(tuple(round(v, 2) for v in det['box'])) if det else None
        T.click_pair = lambda frame, preds_, pair=pair: dict(pair)          # the user's one-time pick
        try:
            with e9.with_hips():
                T.step = M.make_step(T, ev, W, P, lookup, {})
                once, *_ = C.run_once(g, fr, pred, dict(cfg, groups=[g]))
                for k, o in once.items():
                    res['M101'][(g, k)] = {a: inst['lower'] for a, inst in zip('AB', o['legs'])}
                T.step = orig_step
                ks = [k for k in keys if k in dd]
                for k in ks[1:]:
                    t = T.run_track(dd, ks, ks[0], k, fr[ks[0]], pred[ks[0]]); link = T.link_from_tracks(t, pred[k])
                    res['B1'][(g, k)] = {a: (pred[k][link[a]]['lower'] if link.get(a) is not None else None) for a in 'AB'}
        finally:
            T.step, T.click_pair = orig_step, orig_click
    return res


def items():
    picks = json.loads((STORE/'picks.json').read_text(encoding='utf-8'))
    cand = json.loads((H/'judge/pick_candidates.json').read_text(encoding='utf-8'))
    res = run_methods(picks)
    J.mkdir(parents=True, exist_ok=True)
    if (J/'items.json').exists(): raise SystemExit('items.json already exists; not overwritten')
    (J/'outputs.json').write_text(json.dumps({m: {f'{g}|{k}': v for (g, k), v in o.items()} for m, o in res.items()}, ensure_ascii=False), encoding='utf-8')
    merged, claims = {}, []
    for m, o in res.items():
        for (g, k), ab in o.items():
            for a, lower in ab.items():
                for n, jk in JOINTS.items():
                    q = (lower or {}).get(n)
                    present = q is not None and q['score'] >= SCORE_MIN
                    claims.append(dict(method=m, g=g, f=k, athlete=a, joint=n, present=present,
                                       item=None))
                    if not present: continue
                    key = (g, k, jk, round(q['xy'][0]), round(q['xy'][1]))
                    merged.setdefault(key, dict(g=g, f=k, xy=[float(q['xy'][0]), float(q['xy'][1])], joint_ko=jk))
                    claims[-1]['item'] = key
    keys = sorted(merged); random.Random(101).shuffle(keys); ids = {}
    out = []
    for n_, key in enumerate(keys):
        it = merged[key]; g = it['g']; iid = f'i{n_:04d}'; ids[key] = iid
        man = json.loads((H/'packets'/g/'manifest.json').read_text(encoding='utf-8'))
        im = next(x for x in man['images'] if x['source_frame_index'] == it['f']); Wd, Hd = im['width'], im['height']
        side = int(0.6 * min(Wd, Hd)); x1 = int(min(max(0, it['xy'][0] - side / 2), Wd - side)); y1 = int(min(max(0, it['xy'][1] - side / 2), Hd - side))
        pk = picks[g]; bx = cand[g]['boxes']
        out.append(dict(id=iid, g=g, f=it['f'], xy=it['xy'], crop=[x1, y1, x1 + side, y1 + side], pick_frame=cand[g]['frame'], joint_ko=it['joint_ko'],
                        ref_boxes={'A': bx[pk['A']] if pk['A'] is not None else None, 'B': bx[pk['B']] if pk['B'] is not None else None}))
    for c in claims: c['item'] = ids.get(c['item']) if c['item'] else None
    (J/'key.json').write_text(json.dumps(dict(claims=claims, method_params=dict(W=W, P=P), score_min=SCORE_MIN), ensure_ascii=False, indent=0), encoding='utf-8')
    (J/'items.json').write_text(json.dumps(dict(items=out, seed=101), ensure_ascii=False), encoding='utf-8')
    print('items', len(out), 'claims', len(claims), 'present', sum(c['present'] for c in claims))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    {'cands': cands, 'items': items}[sys.argv[1]]()
