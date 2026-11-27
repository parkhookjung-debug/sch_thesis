"""v115 prep (.venv; plan docs/followup12_plan_v115.md): label-free start frame, two detection boxes and automatic click points.
Start frame s = dense frame (not a keyframe, inside the tracked frame list) where the top-2 RTMO-L boxes (score >= 0.5) overlap least.
Click points = RTMW lower-body joints (dense_rtmw legs, score >= 0.3) of the two detections. No ground truth is read.
Output followup12_v115/prompts/<subset>/<g>.json"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import eval_v101_method as M
import eval_v77 as ev

F9 = M.D/'followup9_v111'; F12 = M.D/'followup12_v115'
LOW = ('left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle')


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    for ds in ('dev', 'holdout'):
        cfg = M.load(ds)[2]; (F12/'prompts'/ds).mkdir(parents=True, exist_ok=True)
        for pf in sorted((F9/'prompts'/ds).glob('*.json')):
            d = json.loads(pf.read_text(encoding='utf-8')); g = d['group']
            if g in {f'G{i}' for i in range(81, 200)}: raise SystemExit('G81+ must not be read')
            dn = {f['frame']: f for f in json.loads((cfg['dense']/f'{g}.json').read_text(encoding='utf-8'))['frames']}
            dr = {int(f['frame']): f for f in json.loads((cfg['dense_rtmw']/f'{g}.json').read_text(encoding='utf-8'))['frames']}
            fr = set(d['frames']); keys = set(d['keyframes']); cand = []
            for f in sorted(dn):
                if f not in fr or f in keys or f not in dr: continue
                ps = sorted(range(len(dn[f]['people'])), key=lambda i: -dn[f]['people'][i]['score'])
                if len(ps) < 2 or dn[f]['people'][ps[1]]['score'] < 0.5: continue
                cand.append((ev.iou(dn[f]['people'][ps[0]]['box'], dn[f]['people'][ps[1]]['box']), f, ps[:2]))
            if not cand:
                out = dict(group=g, status='no_start_candidate'); (F12/'prompts'/ds/f'{g}.json').write_text(json.dumps(out), encoding='utf-8'); print(ds, g, 'no candidate'); continue
            io_, s, idx = min(cand)
            people = dn[s]['people']; legs = dr[s]['legs']
            tgt = {}
            for k, i in zip(('1', '2'), idx):
                j = [legs[i][n]['xy'] for n in LOW if legs[i].get(n) and legs[i][n].get('xy') is not None and legs[i][n]['score'] >= 0.3]
                tgt[k] = dict(box=people[i]['box'], det_score=people[i]['score'], joints=j)
            out = dict(d, start_auto=s, start_iou=io_, targets=tgt, rule='v115: label-free start + RTMW clicks')
            (F12/'prompts'/ds/f'{g}.json').write_text(json.dumps(out), encoding='utf-8')
            print(ds, g, 's', s, 'iou', round(io_, 2), 'joints', [len(v['joints']) for v in tgt.values()], flush=True)


if __name__ == '__main__':
    main()
