"""v111 (.venv; plan docs/followup9_plan_v111.md): per-group start frames and simulated prompts.
k0 = existing pick keyframe; k* = keyframe (both athletes with a body box) with the smallest IoU between the two boxes.
Torso click = mean of that athlete's annotated hip points on that frame (only lower-body joints are annotated), else box centre.
Only the start frame's labels are used. Output: followup9_v111/prompts/<subset>/<g>.json"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import eval_v101_method as M
import eval_v102_dam4sam_paths as P

F9 = M.D/'followup9_v111'


def torso(a):
    pts = [a['keypoints'][n]['xy'] for n in ('left_hip', 'right_hip') if a['keypoints'].get(n, {}).get('xy')]
    if pts: return [sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)], 'hips'
    b = a['body_box']; return [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], 'box_centre'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    import eval_v77 as ev
    for ds, src in P.PROMPTS.items():
        ann = M.load(ds)[0]; od = F9/'prompts'/ds; od.mkdir(parents=True, exist_ok=True)
        for pf in sorted(src.glob('*.json')):
            g = pf.stem
            if g in P.BLOCK: raise SystemExit('G81-G88 must not be read')
            if ds == 'harmony' and not g.startswith('HGR'): continue
            doc = json.loads(pf.read_text(encoding='utf-8')); keys = doc['keyframes']; k0 = keys[0]
            fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete' and f['source_frame_index'] in keys}
            def info(k):
                f = fr[k]; ath = {a['athlete_id']: a for a in f['athletes'] if a['identity_visibility'] == 'identifiable' and a['body_box']}
                return {aid: dict(box=a['body_box'], click=torso(a)[0], click_src=torso(a)[1]) for aid, a in ath.items()}
            both = [k for k in keys if k in fr and len(info(k)) == 2]
            kstar = min(both, key=lambda k: (ev.iou(info(k)['A']['box'], info(k)['B']['box']), keys.index(k))) if both else k0
            out = dict(group=g, subset=ds, keyframes=keys, frames=doc['frames'], source=doc['source'], k0=k0, kstar=kstar,
                       start={str(k): info(k) for k in {k0, kstar} if k in fr},
                       kstar_iou=ev.iou(info(kstar)['A']['box'], info(kstar)['B']['box']) if kstar in both else None,
                       k0_iou=ev.iou(info(k0)['A']['box'], info(k0)['B']['box']) if k0 in both else None,
                       scored_keyframes=[k for k in keys if k not in (k0, kstar)])
            (od/f'{g}.json').write_text(json.dumps(out), encoding='utf-8')
            print(ds, g, 'k0', k0, 'k*', kstar, 'iou', None if out['k0_iou'] is None else round(out['k0_iou'], 2), '->', None if out['kstar_iou'] is None else round(out['kstar_iou'], 2), flush=True)


if __name__ == '__main__':
    main()
