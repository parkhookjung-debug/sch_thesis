"""v106 (.venv): prompt files for the "manual first-frame pick" variant (rules docs/followup7_protocol_v106.md).
Copies the v97/v100 DAM4SAM prompt files and replaces pick_boxes by the human body boxes of the pick keyframe ONLY (simulating one
user drag per athlete); an athlete whose box is not identifiable on that frame is not picked. No other frame's labels are used.
Output: followup7_v106/prompts/<subset>/<group>.json"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v101_method as M
import eval_v102_dam4sam_paths as P

F7 = M.D/'followup7_v106'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    import eval_v97_candidates as C
    fails = {}
    for ds, src in P.PROMPTS.items():
        ann = M.load(ds)[0]
        od = F7/'prompts'/ds; od.mkdir(parents=True, exist_ok=True)
        for pf in sorted(src.glob('*.json')):
            g = pf.stem
            if g in P.BLOCK: raise SystemExit('G81-G88 must not be read')
            if ds == 'harmony' and not g.startswith('HGR'): continue
            doc = json.loads(pf.read_text(encoding='utf-8')); k0 = doc['keyframes'][0]
            assert doc['frames'][0] == k0, (g, doc['frames'][0], k0)
            f0 = next(f for f in ann[g]['frames'] if f['source_frame_index'] == k0)
            boxes = C.boxes_of(f0)
            doc = dict(doc, pick_boxes={a: boxes.get(a) for a in 'AB'}, pick_rule='human body box of the pick keyframe only (simulated user drag), v106')
            (od/f'{g}.json').write_text(json.dumps(doc), encoding='utf-8')
            if any(boxes.get(a) is None for a in 'AB'): fails[f'{ds}/{g}'] = [a for a in 'AB' if boxes.get(a) is None]
    (F7/'pick_unidentifiable.json').write_text(json.dumps(fails, indent=1), encoding='utf-8'); print('not pickable:', fails)


if __name__ == '__main__':
    main()
