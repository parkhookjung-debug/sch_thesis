"""v115 tracking (.venv-dam4sam): v113 tracker/correction code, but label-free: start frame s and the two RTMO boxes from prep,
automatic clicks from the two detections' RTMW leg joints (negative: other target's joints inside my mask; positive: my joints
outside my mask; max 3 rounds). Output followup12_v115/track/raw/<subset>/<g>/{track.json, kf_*.png} (bit0 = target 1, bit1 = target 2).
Usage: track_a.py <subset> [group ...]"""
import gc
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'followup10_v113')); sys.path.insert(0, str(HERE.parent/'followup9_v111')); sys.path.insert(0, str(HERE.parent))
import track_c as TC   # corrected_mask, run_pass (v113), TV.gpu_temp

import numpy as np
import torch
from PIL import Image

F12 = TC.R.D/'followup12_v115'


def main():
    from dam4sam_tracker import DAM4SAMTracker
    sys.stdout.reconfigure(encoding='utf-8'); subset = sys.argv[1]; only = set(sys.argv[2:])
    for pf in sorted((F12/'prompts'/subset).glob('*.json')):
        if only and pf.stem not in only: continue
        doc = json.loads(pf.read_text(encoding='utf-8')); g = doc['group']
        if g in {f'G{i}' for i in range(81, 200)}: raise SystemExit('G81+ must not be read')
        od = F12/'track/raw'/subset/g
        if (od/'track.json').exists() or doc.get('status'): continue
        tc = TC.TV.gpu_temp()
        while tc is not None and tc > 90:
            print(dict(gpu_c=tc, action='waiting to cool'), flush=True); time.sleep(120); tc = TC.TV.gpu_temp()
            if tc is not None and tc < 80: break
        od.mkdir(parents=True, exist_ok=True); t0 = time.time(); s = doc['start_auto']; tg = doc['targets']
        rgb0 = next(x for f, x in TC.R.read_frames(doc['source'], [s])); im0 = Image.fromarray(rgb0)
        init, cost = {}, {}
        for k, o in (('1', '2'), ('2', '1')):
            t = DAM4SAMTracker('sam21pp-L')
            with torch.no_grad():
                m, c = TC.corrected_mask(t, im0, tg[k]['box'], tg[k]['joints'], tg[o]['joints'])
            init['A' if k == '1' else 'B'] = m; cost[k] = c          # slot A = target 1, slot B = target 2 (renamed later at k0)
            t.inference_state = None; del t.predictor; del t; gc.collect(); torch.cuda.empty_cache()
        fr = doc['frames']; keys = set(doc['keyframes'])
        rows = TC.run_pass(doc, [f for f in fr if f >= s], s, init, keys, od)
        bwd = [f for f in fr if f <= s][::-1]
        if len(bwd) > 1: rows = TC.run_pass(doc, bwd, s, init, keys - {s}, od)[::-1][:-1] + rows
        (od/'track.json').write_text(json.dumps(dict(group=g, variant='v115_raw', start_frame=s, correction=cost, frames_out=len(rows),
                                                    sec=round(time.time() - t0), rows=rows)), encoding='utf-8')
        print(dict(group=g, clicks=sum(c['n_pos'] + c['n_neg'] for c in cost.values()), frames=len(rows), sec=round(time.time() - t0), gpu_c=TC.TV.gpu_temp()), flush=True)


if __name__ == '__main__':
    main()
