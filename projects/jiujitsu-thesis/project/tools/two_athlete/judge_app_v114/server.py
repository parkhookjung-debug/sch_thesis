"""v114 ownership judging tool (copy of v101; local only, 127.0.0.1:8817). Items: followup11_v114/judge; answers: data/annotations/judge_v114.
The pick phase is pre-filled from the start-fix boxes (picks.json, pick_candidates.json in the item folder); reference crops come from the start frame.
Original v101 docstring: Two phases, both saved append-only under data/annotations/judge_v101/:
  pick  : per group, on the athlete-pick frame the RTMO/RTMW person candidates are drawn as numbered boxes; the user clicks the
          candidate that is athlete A (top athlete in this first frame, v81 rule) and then B -> picks.json
  judge : items (one predicted lower-body joint each, method hidden, shuffled, identical points merged) are shown one at a time
          with crops of A and B from the pick frame; the user presses 1=A, 2=B, 3=neither (wrong place), 4=cannot tell -> judgments.jsonl
No ground truth and no method names are shown. Closing the console window stops the server."""
import json
import os
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
import webbrowser
from urllib.parse import urlparse, parse_qs

ROOT = Path('D:/Assign/JIUJITSU')
H = ROOT/'data/derived/two_athlete/holdout_v101'
F14 = ROOT/'data/derived/two_athlete/followup11_v114'
STORE = Path(os.environ.get('JUDGE_V114_STORE', ROOT/'data/annotations/judge_v114'))      # env overrides only for tool self-tests
J = Path(os.environ.get('JUDGE_V114_ITEMS', F14/'judge'))
APP = Path(__file__).resolve().parent
LOCK = threading.Lock()
TOKEN = secrets.token_hex(16)


def jload(p, default):
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default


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
            picks = jload(STORE/'picks.json', {}); cand = jload(J/'pick_candidates.json', {})
            items = jload(J/'items.json', {}).get('items', [])
            done = {}
            if (STORE/'judgments.jsonl').exists():
                for line in (STORE/'judgments.jsonl').read_text(encoding='utf-8').splitlines():
                    if not line.strip(): continue
                    r = json.loads(line)
                    if r['label'] == 'UNDO': done.pop(r['item'], None)
                    else: done[r['item']] = r['label']
            return self.send(200, dict(token=TOKEN, groups=sorted(cand), picks=picks, pick_candidates=cand, items=items, done=done))
        if u.path == '/img':
            p = (H/'packets'/q['g'][0]/'frames'/f"{int(q['f'][0]):05d}.png").resolve()
            if not p.exists(): p = (F14/'ref_frames'/q['g'][0]/f"{int(q['f'][0]):05d}.png").resolve()
            if not (H.resolve() in p.parents or F14.resolve() in p.parents) or not p.exists(): return self.send(404, {'error': 'no image'})
            return self.send(200, p.read_bytes(), 'image/png')
        return self.send(404, {'error': 'not found'})

    def do_POST(self):
        if self.headers.get('X-Token') != TOKEN or self.headers.get('Origin', '').rstrip('/') not in (f'http://127.0.0.1:{self.server.server_port}', ''):
            return self.send(403, {'error': 'forbidden'})
        data = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
        STORE.mkdir(parents=True, exist_ok=True)
        with LOCK:
            if self.path == '/api/pick':
                picks = jload(STORE/'picks.json', {}); picks[data['group']] = dict(A=data['A'], B=data['B'], saved_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
                tmp = STORE/'picks.json.tmp'; tmp.write_text(json.dumps(picks, ensure_ascii=False, indent=1), encoding='utf-8'); tmp.replace(STORE/'picks.json')
                built = None
                if False:   # v114: items are built by followup11_v114/pipeline.py, never by the v101 builder
                    # all athletes picked -> run the two methods with these picks and build the judging items (about 1-3 min)
                    r = subprocess.run([sys.executable, str(APP.parent/'eval_v101_new_build.py'), 'items'], capture_output=True, text=True, encoding='utf-8', errors='replace')
                    (STORE/'build_items.log').write_text(r.stdout + r.stderr, encoding='utf-8'); built = r.returncode == 0
                return self.send(200, {'ok': True, 'built': built})
            if self.path == '/api/judge':
                if data.get('label') not in ('A', 'B', 'neither', 'unsure', 'UNDO'): return self.send(400, {'error': 'bad label'})
                with (STORE/'judgments.jsonl').open('a', encoding='utf-8') as fh:
                    fh.write(json.dumps(dict(item=data['item'], label=data['label'], t=time.time()), ensure_ascii=False) + '\n')
                return self.send(200, {'ok': True})
        return self.send(404, {'error': 'not found'})


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    srv = None
    for port in range(8817, 8827):
        try: srv = ThreadingHTTPServer(('127.0.0.1', port), Handler); break
        except OSError: continue
    url = f'http://127.0.0.1:{srv.server_port}'
    print('소유권 판정 도구 v114:', url, '\n저장 위치:', STORE, '\n작업 중에는 이 창을 닫지 마세요.', flush=True)
    if '--no-browser' not in sys.argv: webbrowser.open(url)
    srv.serve_forever()


if __name__ == '__main__':
    main()
