"""v114 tracking (.venv-dam4sam; plan docs/followup11_plan_v114.md). For each G81-G88 group with a saved start-fix
(data/annotations/startfix_v114/<g>.json): start masks from the user's boxes (box-only) and from box + the user's clicks (click5),
same decoder path as v116; DAM4SAM sam21pp-L forward + backward over the v101 dense frames; keyframe masks saved for the 5 test
keyframes. Also saves the start frame image (judging reference). Outputs are NOT inspected before judging.
Output followup11_v114/{track/<cond>/<g>/, ref_frames/<g>/<frame>.png}"""
import ast
import gc
import json
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'followup13_v116')); sys.path.insert(0, str(HERE.parent/'followup10_v113')); sys.path.insert(0, str(HERE.parent/'followup9_v111')); sys.path.insert(0, str(HERE.parent))
import track_c as TC
import track_n as TN

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path('D:/Assign/JIUJITSU'); D = ROOT/'data/derived/two_athlete'; H = D/'holdout_v101'; import os
F14 = Path(os.environ.get('V114_OUT', D/'followup11_v114'))    # env override only for the tool self-test
SAVE = Path(os.environ.get('V114_SAVE', ROOT/'data/annotations/startfix_v114'))


def sources():
    txt = (ROOT/'tools/two_athlete/holdout_packets_v101.py').read_text(encoding='utf-8')
    m = re.search(r"GROUPS = (\{.*?\n\})", txt, re.S)
    return {g: str(H/'sources'/v[1].split('/')[0]/'source.mp4') for g, v in ast.literal_eval(m.group(1).replace("SRC/'", "'")).items()}


def start_masks(im, rec):
    from dam4sam_tracker import DAM4SAMTracker
    out = {'box': {}, 'click5': {}}
    t = DAM4SAMTracker('sam21pp-L')
    with torch.no_grad():
        t.img_width, t.img_height = im.width, im.height; t.inference_state = t.init_state_tw(); st = t.inference_state
        st['video_height'], st['video_width'] = im.size[1], im.size[0]; st['images'] = {0: t._prepare_image(im)}; st['num_frames'] = 1
        t.predictor.reset_state(st); t.predictor._get_image_feature(st, frame_idx=0, batch_size=1)
        for a in 'AB':
            r = rec[a]; box = list(r['box'])
            out['box'][a] = TN.decode(t, box, [], []) > 0
            pos = [c['xy'] for c in r['clicks'] if c['kind'] == 'pos']; neg = [c['xy'] for c in r['clicks'] if c['kind'] == 'neg']
            out['click5'][a] = TN.decode(t, box, pos, neg) > 0
    t.inference_state = None; del t.predictor; del t; gc.collect(); torch.cuda.empty_cache()
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8'); src = sources()
    for sp in sorted(SAVE.glob('G8*.json')):
        rec = json.loads(sp.read_text(encoding='utf-8')); g = rec['g']; s = int(rec['frame'])
        if g not in {f'G{i}' for i in range(81, 89)}: continue
        dirs = {c: F14/'track'/c/g for c in ('box', 'click5')}
        if all((d/'track.json').exists() for d in dirs.values()): continue
        tc = TC.TV.gpu_temp()
        while tc is not None and tc > 90:
            print(dict(gpu_c=tc, action='waiting to cool'), flush=True); time.sleep(120); tc = TC.TV.gpu_temp()
            if tc is not None and tc < 80: break
        man = json.loads((H/'packets'/g/'manifest.json').read_text(encoding='utf-8')); keys = [im['source_frame_index'] for im in man['images']]
        frames = [f['frame'] for f in json.loads((H/'dense'/f'{g}.json').read_text(encoding='utf-8'))['frames']]
        doc = dict(source=dict(kind='video', path=src[g]), frames=frames)
        rgb = next(x for f, x in TC.R.read_frames(doc['source'], [s])); im0 = Image.fromarray(rgb)
        (F14/'ref_frames'/g).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(F14/'ref_frames'/g/f'{s:05d}.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        M = start_masks(im0, rec); t0 = time.time()
        for c, od in dirs.items():
            if (od/'track.json').exists(): continue
            od.mkdir(parents=True, exist_ok=True); init = {a: M[c][a].astype(np.uint8) for a in 'AB'}
            rows = TC.run_pass(doc, [f for f in frames if f >= s], s, init, set(keys[1:]), od)
            bwd = [f for f in frames if f <= s][::-1]
            if len(bwd) > 1: rows = TC.run_pass(doc, bwd, s, init, set(keys[1:]) - {s}, od)[::-1][:-1] + rows
            (od/'track.json').write_text(json.dumps(dict(group=g, cond=c, start_frame=s, frames_out=len(rows), rows=rows)), encoding='utf-8')
            print(dict(group=g, cond=c, sec=round(time.time() - t0), gpu_c=TC.TV.gpu_temp()), flush=True)


if __name__ == '__main__':
    main()
