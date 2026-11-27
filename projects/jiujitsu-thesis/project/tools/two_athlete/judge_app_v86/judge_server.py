"""v86 judgement tool server (loopback only). Shows RTMW hips/knees/ankles; the annotator judges each joint.
Storage: <output>/<group>/head.json + revisions/<sha256>.json (append-only, parent links). Separate from point annotations."""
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
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent/'review_app_v85'))
import judge_v86 as J
from multi_server import frame_defaults


def enc(v): return (json.dumps(v, ensure_ascii=False, sort_keys=True) + '\n').encode('utf-8')


class Conflict(Exception): pass


class Store:
    def __init__(self, packets, output):
        self.packets, self.output = Path(packets), Path(output)
        self.groups = sorted(p.name for p in self.packets.iterdir() if (p/'manifest.json').exists() and (J.RTMW_ROOT/(p.name + '.json')).exists())
        self.cache, self.lock = {}, threading.RLock()

    def ctx(self, g):
        if g not in self.groups: raise ValueError('Unknown group')
        if g not in self.cache:
            man = json.loads((self.packets/g/'manifest.json').read_text(encoding='utf-8'))
            inst = J.model_instances(json.loads((J.RTMW_ROOT/(g + '.json')).read_text(encoding='utf-8')))
            self.cache[g] = (man, inst)
        return self.cache[g]

    def load(self, g):
        with self.lock:
            man, inst = self.ctx(g); d = self.output/g
            if not (d/'head.json').exists():
                return self._commit(g, J.blank_review(man, inst, frame_defaults(g, man)), None)
            rev = json.loads((d/'head.json').read_text(encoding='utf-8'))['revision']
            if not re.fullmatch(r'[0-9a-f]{64}', rev): raise ValueError('Bad revision')
            data = (d/'revisions'/f'{rev}.json').read_bytes()
            if hashlib.sha256(data).hexdigest() != rev: raise ValueError('Revision integrity failure')
            review = json.loads(data)['review']; J.validate(review, man, inst)
            return dict(revision=rev, review=review)

    def _commit(self, g, review, parent):
        man, inst = self.ctx(g); J.validate(review, man, inst)
        d = self.output/g; (d/'revisions').mkdir(parents=True, exist_ok=True)
        data = enc(dict(parent_revision=parent, saved_at=datetime.now(timezone.utc).isoformat(), review=review))
        rev = hashlib.sha256(data).hexdigest(); p = d/'revisions'/f'{rev}.json'
        if not p.exists(): p.write_bytes(data)
        tmp = d/'head.tmp'; tmp.write_bytes(enc(dict(revision=rev))); os.replace(tmp, d/'head.json')
        return dict(revision=rev, review=review)

    def save(self, g, review, expected):
        with self.lock:
            cur = self.load(g)
            if cur['revision'] != expected: raise Conflict()
            for k in ('schema', 'source_group', 'source_sha256', 'model', 'not_ground_truth'):
                if review.get(k) != cur['review'].get(k): raise ValueError('Immutable field changed')
            if review == cur['review']: return cur
            return self._commit(g, review, expected)

    def progress(self):
        rows = []
        for g in self.groups:
            head = self.output/g/'head.json'; done = 0; n = len(json.loads((self.packets/g/'manifest.json').read_text(encoding='utf-8'))['images'])
            if head.exists():
                rev = json.loads(head.read_text(encoding='utf-8'))['revision']
                done = sum(f['review_status'] == 'complete' for f in json.loads((self.output/g/'revisions'/f'{rev}.json').read_text(encoding='utf-8'))['review']['frames'])
            rows.append(dict(group=g, frames=n, complete=done))
        return rows


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, status, body, ctype):
        self.send_response(status); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store'); self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; frame-ancestors 'none'")
        self.end_headers(); self.wfile.write(body)

    def js(self, status, v): self.send(status, enc(v), 'application/json; charset=utf-8')

    def ok_host(self): return self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'

    def do_GET(self):
        if not self.ok_host(): return self.js(403, {'error': 'Invalid host'})
        u = urlparse(self.path); q = parse_qs(u.query); S = self.server.store
        try:
            if u.path == '/api/groups': return self.js(200, {'groups': S.progress()})
            if u.path == '/api/session':
                g = q.get('group', [''])[0]; man, inst = S.ctx(g)
                return self.js(200, {**S.load(g), 'group': g, 'manifest': man,
                                     'instances': {str(k): v for k, v in inst.items()}, 'csrf': self.server.csrf})
            m = re.fullmatch(r'/images/([GV]\d\d)/(\d{5,7}\.png)', u.path)
            if m:
                S.ctx(m[1]); p = S.packets/m[1]/'frames'/m[2]
                if p.is_file(): return self.send(200, p.read_bytes(), 'image/png')
                return self.js(404, {'error': 'Not found'})
            names = {'/': ('index.html', 'text/html; charset=utf-8'), '/app.js': ('app.js', 'text/javascript; charset=utf-8')}
            if u.path in names:
                n, t = names[u.path]; return self.send(200, (HERE/n).read_bytes(), t)
            return self.js(404, {'error': 'Not found'})
        except (ValueError, KeyError, TypeError) as e:
            return self.js(400, {'error': str(e)})

    def do_POST(self):
        origin = f'http://127.0.0.1:{self.server.server_port}'
        if not self.ok_host() or self.headers.get('Origin') != origin or self.headers.get('X-CSRF') != self.server.csrf:
            return self.js(403, {'error': 'Request origin/token rejected'})
        if self.path != '/api/save': return self.js(404, {'error': 'Not found'})
        try:
            n = int(self.headers.get('Content-Length', '0'))
            if not 0 < n <= 2_000_000: raise ValueError('Bad size')
            d = json.loads(self.rfile.read(n))
            self.js(200, self.server.store.save(d['group'], d['review'], d['expected_revision']))
        except Conflict:
            self.js(409, {'error': '다른 창의 저장 내용과 충돌했습니다. 새로고침 하세요.'})
        except (ValueError, KeyError, TypeError) as e:
            self.js(400, {'error': '입력 검증 실패: ' + str(e)})


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--packets', type=Path, required=True); a.add_argument('--output', type=Path, required=True)
    a.add_argument('--port', type=int, default=8775); a.add_argument('--no-browser', action='store_true')
    x = a.parse_args(); x.output.mkdir(parents=True, exist_ok=True)
    lock = x.output/'.judge_server.lock'
    with lock.open('x', encoding='ascii') as s: s.write(str(os.getpid()))
    server = None
    try:
        for port in range(x.port, x.port + 10):
            try: server = ThreadingHTTPServer(('127.0.0.1', port), Handler); break
            except OSError: continue
        if server is None: raise RuntimeError('No free port')
        server.store, server.csrf = Store(x.packets, x.output), secrets.token_urlsafe(32)
        url = f'http://127.0.0.1:{server.server_port}'
        (x.output/'judge_server_state.json').write_bytes(enc({'pid': os.getpid(), 'port': server.server_port, 'url': url}))
        print(f'정답 판정 도구: {url}  (이 창을 닫으면 종료됩니다)', flush=True)
        if not x.no_browser: webbrowser.open(url)
        server.serve_forever()
    finally:
        if server: server.server_close()
        lock.unlink()


if __name__ == '__main__':
    main()
