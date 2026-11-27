"""v114 start-mask correction tool (local only, 127.0.0.1:8816; run with .venv-dam4sam, GPU).
Per group: an automatically suggested start frame (no ground truth: the dense frame, outside the test keyframes, where the two
highest-scoring RTMO boxes overlap least; the user may change it). The user drags a box for athlete A and B, sees the SAM mask
(same DAM4SAM sam21pp-L decoder path as v113), adds 'not here' (negative) / 'include' (positive) clicks, recomputes (max 3 rounds
per athlete) and saves. No ground truth or scores are shown.
Env: STARTFIX_SET = v101 (G81-G88, default) | devtest (G71-G80, tool self-test only).
Saved append-only: data/annotations/startfix_v114[_devtest]/<group>.json (+ log.jsonl)"""
import base64
import io
import json
import os
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import secrets
import sys
import threading
import time
import webbrowser
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np

ROOT = Path('D:/Assign/JIUJITSU'); D = ROOT/'data/derived/two_athlete'; APP = Path(__file__).resolve().parent
SET = os.environ.get('STARTFIX_SET', 'v101')
STORE = ROOT/'data/annotations'/('startfix_v114' if SET == 'v101' else 'startfix_v114_devtest')
TOKEN = secrets.token_hex(16); LOCK = threading.Lock(); PORT = 8816


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def load_set():
    """{group: dict(video, frames(dense), boxes{frame: [box,...]}, keyframes, pick_frame)}"""
    out = {}
    if SET == 'v101':
        H = D/'holdout_v101'
        src = {}
        txt = (ROOT/'tools/two_athlete/holdout_packets_v101.py').read_text(encoding='utf-8')
        import ast, re
        m = re.search(r"GROUPS = (\{.*?\n\})", txt, re.S)
        for g, v in ast.literal_eval(m.group(1).replace("SRC/'", "'")).items(): src[g] = str(H/'sources'/v[1].split('/')[0]/'source.mp4')
        groups = sorted(p.name for p in (H/'packets').iterdir() if (H/'dense'/f'{p.name}.json').exists())
        for g in groups:
            man = json.loads((H/'packets'/g/'manifest.json').read_text(encoding='utf-8'))
            keys = [im['source_frame_index'] for im in man['images']]
            dn = json.loads((H/'dense'/f'{g}.json').read_text(encoding='utf-8'))
            out[g] = dict(video=src[g], keyframes=keys, pick_frame=keys[0], frames=[f['frame'] for f in dn['frames']],
                          boxes={f['frame']: [(p['box'], p['score']) for p in f['people']] for f in dn['frames']})
    else:   # devtest: G71-G80 (development data; tool self-test only)
        for pf in sorted((D/'followup2_v100/prompts/holdout').glob('*.json')):
            d = json.loads(pf.read_text(encoding='utf-8')); g = d['group']
            dn = json.loads((D/'holdout_v96/dense'/f'{g}.json').read_text(encoding='utf-8'))
            out[g] = dict(video=d['source']['path'], keyframes=d['keyframes'], pick_frame=d['pick_frame'], frames=[f['frame'] for f in dn['frames']],
                          boxes={f['frame']: [(p['box'], p['score']) for p in f['people']] for f in dn['frames']})
    for g, v in out.items():
        cand = []
        for f in v['frames']:
            if f in v['keyframes']: continue
            bs = sorted(v['boxes'].get(f, []), key=lambda b: -b[1])
            if len(bs) >= 2 and bs[1][1] >= 0.5: cand.append((iou(bs[0][0], bs[1][0]), f))
        v['suggest'] = min(cand)[1] if cand else v['frames'][0]
    return out


SETS = load_set()
FRAME_CACHE = {}


def frame(g, f):
    k = (g, f)
    if k not in FRAME_CACHE:
        cap = cv2.VideoCapture(SETS[g]['video']); cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f - 30)); idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)); img = None
        while idx <= f:
            ok, bgr = cap.read()
            if not ok: break
            if idx == f: img = bgr
            idx += 1
        cap.release()
        if len(FRAME_CACHE) > 40: FRAME_CACHE.clear()
        FRAME_CACHE[k] = img
    return FRAME_CACHE[k]


# ---- SAM mask (same decoder path as v113 track_c.corrected_mask) ----
sys.path.insert(0, str(ROOT/'tools/two_athlete/followup9_v111')); sys.path.insert(0, str(ROOT/'tools/two_athlete'))
_T = None


_STATE = {}   # (g, f) -> prepared single-frame state (image features computed once, reused for every click)


def sam_mask(g, f, box, pos, neg):
    """Same decoder path as v116 track_n.decode (DAM4SAM sam21pp-L): box corners + positive/negative points."""
    global _T
    import torch
    from PIL import Image
    import track as TV           # chdir to the DAM4SAM repo, imports its tracker
    from dam4sam_tracker import DAM4SAMTracker
    sys.path.insert(0, str(ROOT/'tools/two_athlete/followup13_v116'))
    import track_n as TN
    if _T is None: _T = DAM4SAMTracker('sam21pp-L')
    t = _T
    with torch.no_grad():
        if (g, f) not in _STATE:
            _STATE.clear(); torch.cuda.empty_cache()
            im = Image.fromarray(cv2.cvtColor(frame(g, f), cv2.COLOR_BGR2RGB))
            t.img_width, t.img_height = im.width, im.height; t.inference_state = t.init_state_tw(); st = t.inference_state
            st['video_height'], st['video_width'] = im.size[1], im.size[0]; st['images'] = {0: t._prepare_image(im)}; st['num_frames'] = 1
            t.predictor.reset_state(st); t.predictor._get_image_feature(st, frame_idx=0, batch_size=1)
            _STATE[(g, f)] = (st, im.width, im.height)
        st, w, h = _STATE[(g, f)]; t.inference_state = st; t.img_width, t.img_height = w, h
        m = TN.decode(t, list(box), [list(p) for p in pos], [list(p) for p in neg])
    return m > 0


def png_b64(arr):
    ok, buf = cv2.imencode('.png', arr); return base64.b64encode(buf.tobytes()).decode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype='application/json; charset=utf-8'):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b))); self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path in ('/', '/index.html'): return self.send(200, (APP/'index.html').read_bytes(), 'text/html; charset=utf-8')
        if u.path == '/app.js': return self.send(200, (APP/'app.js').read_bytes(), 'text/javascript; charset=utf-8')
        if u.path == '/api/state':
            saved = {p.stem: json.loads(p.read_text(encoding='utf-8')) for p in STORE.glob('G*.json')} if STORE.exists() else {}
            return self.send(200, dict(token=TOKEN, set=SET, groups={g: dict(frames=v['frames'], suggest=v['suggest'], pick_frame=v['pick_frame'], keyframes=v['keyframes'])
                                                                    for g, v in SETS.items()}, saved=sorted(saved)))
        if u.path == '/img':
            g = q['g'][0]; f = int(q['f'][0])
            if g not in SETS: return self.send(404, {'error': 'no group'})
            img = frame(g, f)
            if img is None: return self.send(404, {'error': 'no frame'})
            ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 88]); return self.send(200, buf.tobytes(), 'image/jpeg')
        return self.send(404, {'error': 'not found'})

    def do_POST(self):
        if self.headers.get('X-Token') != TOKEN: return self.send(403, {'error': 'forbidden'})
        data = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
        if self.path == '/api/mask':
            with LOCK:
                m = sam_mask(data['g'], int(data['f']), data['box'], data.get('pos', []), data.get('neg', []))
            rgba = np.zeros((m.shape[0], m.shape[1], 4), np.uint8); col = (255, 120, 40) if data.get('who') == 'A' else (40, 140, 255)
            rgba[m] = (*col, 110)
            return self.send(200, dict(png=png_b64(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)), area=int(m.sum())))
        if self.path == '/api/save':
            if (STORE/'pipeline_started.txt').exists():   # finished set: never overwrite (redo goes to a new versioned folder)
                return self.send(409, {'error': 'locked'})
            STORE.mkdir(parents=True, exist_ok=True)
            rec = dict(data, saved_at=time.strftime('%Y-%m-%dT%H:%M:%S'), suggested_frame=SETS[data['g']]['suggest'], tool='startfix_v114')
            with LOCK:
                (STORE/f"{data['g']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding='utf-8')
                with (STORE/'log.jsonl').open('a', encoding='utf-8') as fh: fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
                started = False
                if SET == 'v101' and set(SETS) <= {p.stem for p in STORE.glob('G*.json')} and not (STORE/'pipeline_started.txt').exists():
                    # all groups saved -> tracking / pose / judging items in a separate process (keeps running after this tool is closed)
                    import subprocess
                    subprocess.Popen([str(ROOT/'.venv/Scripts/python.exe'), str(ROOT/'tools/two_athlete/followup11_v114/run_v114.py')], cwd=str(ROOT),
                                     creationflags=0x00000008 | 0x00000200)   # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
                    (STORE/'pipeline_started.txt').write_text(time.strftime('%Y-%m-%dT%H:%M:%S'), encoding='utf-8'); started = True
            return self.send(200, {'ok': True, 'pipeline_started': started})
        return self.send(404, {'error': 'not found'})


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    srv = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    print(f'시작 보정 도구 v114 ({SET}): http://127.0.0.1:{PORT}/  - 작업 중에는 이 창을 닫지 마세요.', flush=True)
    if os.environ.get('STARTFIX_NO_BROWSER') != '1': webbrowser.open(f'http://127.0.0.1:{PORT}/')
    srv.serve_forever()
