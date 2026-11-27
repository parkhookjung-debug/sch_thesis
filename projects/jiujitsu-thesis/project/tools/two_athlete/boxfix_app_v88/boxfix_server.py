"""v88 box-repair server (loopback only). Shows saved joint points + saved boxes; the user redraws boxes only.
Fixed boxes go to data/annotations/box_fix_v88/<group> (append-only revisions). Point annotations are read-only here."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sys
import threading
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import box_fix_v88 as BF

PACKETS = BF.ROOT/'data/derived/two_athlete/eval_keyframes_v79/packets'


def enc(v): return (json.dumps(v, ensure_ascii=False, sort_keys=True) + '\n').encode('utf-8')


class Conflict(Exception): pass


class Store:
    def __init__(self, out):
        self.out = Path(out); self.lock = threading.RLock()

    def manifest(self, g):
        if not re.fullmatch(r'[GV]\d\d', g) or not (PACKETS/g/'manifest.json').exists(): raise ValueError('Unknown group')
        return json.loads((PACKETS/g/'manifest.json').read_text(encoding='utf-8'))

    def load(self, g):
        with self.lock:
            rev, c = BF.latest(self.out/g)
            if rev is None: return dict(revision=None, doc=BF.blank_fix(g))
            data = (self.out/g/'revisions'/f'{rev}.json').read_bytes()
            if hashlib.sha256(data).hexdigest() != rev: raise ValueError('Revision integrity failure')
            return dict(revision=rev, doc=c['doc'])

    def save(self, g, doc, expected):
        with self.lock:
            cur = self.load(g)
            if cur['revision'] != expected: raise Conflict()
            if doc.get('source_group') != g: raise ValueError('Group mismatch')
            BF.validate_fix(doc, self.manifest(g))
            d = self.out/g; (d/'revisions').mkdir(parents=True, exist_ok=True)
            data = enc(dict(parent_revision=expected, saved_at=datetime.now(timezone.utc).isoformat(), doc=doc))
            rev = hashlib.sha256(data).hexdigest(); p = d/'revisions'/f'{rev}.json'
            if not p.exists(): p.write_bytes(data)
            tmp = d/'head.tmp'; tmp.write_bytes(enc(dict(revision=rev))); os.replace(tmp, d/'head.json')
            return dict(revision=rev)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, s, b, t):
        self.send_response(s); self.send_header('Content-Type', t); self.send_header('Content-Length', str(len(b))); self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; frame-ancestors 'none'")
        self.end_headers(); self.wfile.write(b)

    def js(self, s, v): self.send(s, enc(v), 'application/json; charset=utf-8')

    def ok_host(self): return self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'

    def do_GET(self):
        if not self.ok_host(): return self.js(403, {'error': 'Invalid host'})
        u = urlparse(self.path); q = parse_qs(u.query); S = self.server.store
        try:
            if u.path == '/api/queue':
                pts = BF.load_points(); items = BF.queue(pts)
                done = {}
                for g in {i['group'] for i in items}: done[g] = S.load(g)['doc']['frames']
                for i in items: i['status'] = (done[i['group']].get(str(i['frame'])) or {}).get('status')
                pending = [(g, f['source_frame_index']) for g, r in pts.items() for f in r['frames']
                           if f['review_status'] != 'complete' and any(k['occlusion'] != 'unreviewed' for a in f['athletes'] for k in a['keypoints'].values())]
                v02 = sum(f['review_status'] == 'complete' for f in pts.get('V02', {'frames': []})['frames'])
                return self.js(200, dict(items=items, unfinished_point_frames=pending, v02_complete=v02))
            if u.path == '/api/group':
                g = q.get('group', [''])[0]; man = S.manifest(g); pts = BF.load_points()[g]; fx = S.load(g)
                return self.js(200, dict(group=g, manifest=man, points=pts, fix=fx['doc'], revision=fx['revision'], csrf=self.server.csrf))
            m = re.fullmatch(r'/images/([GV]\d\d)/(\d{5,7}\.png)', u.path)
            if m:
                p = PACKETS/m[1]/'frames'/m[2]
                return self.send(200, p.read_bytes(), 'image/png') if p.is_file() else self.js(404, {'error': 'Not found'})
            names = {'/': ('index.html', 'text/html; charset=utf-8'), '/app.js': ('app.js', 'text/javascript; charset=utf-8')}
            if u.path in names: n, t = names[u.path]; return self.send(200, (HERE/n).read_bytes(), t)
            return self.js(404, {'error': 'Not found'})
        except (ValueError, KeyError, TypeError) as e:
            return self.js(400, {'error': str(e)})

    def do_POST(self):
        origin = f'http://127.0.0.1:{self.server.server_port}'
        if not self.ok_host() or self.headers.get('Origin') != origin or self.headers.get('X-CSRF') != self.server.csrf:
            return self.js(403, {'error': 'Request origin/token rejected'})
        try:
            n = int(self.headers.get('Content-Length', '0'))
            if not 0 < n <= 2_000_000: raise ValueError('Bad size')
            d = json.loads(self.rfile.read(n))
            self.js(200, self.server.store.save(d['group'], d['doc'], d['expected_revision']))
        except Conflict:
            self.js(409, {'error': '다른 창의 저장과 충돌했습니다. 새로고침 하세요.'})
        except (ValueError, KeyError, TypeError) as e:
            self.js(400, {'error': '저장 실패: ' + str(e)})


def main():
    a = argparse.ArgumentParser(); a.add_argument('--output', type=Path, default=BF.FIXES); a.add_argument('--port', type=int, default=8785)
    a.add_argument('--no-browser', action='store_true'); x = a.parse_args(); x.output.mkdir(parents=True, exist_ok=True)
    lock = x.output/'.boxfix_server.lock'
    with lock.open('x', encoding='ascii') as s: s.write(str(os.getpid()))
    server = None
    try:
        for port in range(x.port, x.port + 10):
            try: server = ThreadingHTTPServer(('127.0.0.1', port), Handler); break
            except OSError: continue
        server.store, server.csrf = Store(x.output), secrets.token_urlsafe(32)
        url = f'http://127.0.0.1:{server.server_port}'
        (x.output/'boxfix_server_state.json').write_bytes(enc({'pid': os.getpid(), 'port': server.server_port, 'url': url}))
        print(f'박스 수정 도구: {url}  (이 창을 닫으면 종료됩니다)', flush=True)
        if not x.no_browser: webbrowser.open(url)
        server.serve_forever()
    finally:
        if server: server.server_close()
        lock.unlink()


if __name__ == '__main__':
    main()
