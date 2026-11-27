"""v89 second-annotator tool (loopback only). Self-contained: runs from a bundle folder
(<bundle>/app, <bundle>/packets/<group>/...) on this PC or another PC with Python 3.11+ (stdlib only).
- Reviewer slot is fixed to 2; annotator 1's annotations and model outputs are not in the bundle at all.
- Only the selected frames are in each packet (annotator2_selection_v89.json).
- Prefill: scene transition = "none" only; position is NOT prefilled (kept independent for kappa).
- Context video = short WebM clip around the selected frames (clip.webm + clip.json offset)."""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import sys
import threading
import webbrowser
from http.server import ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import review_server as rs   # ReviewStore (v79 schema validator), Handler helpers


class Packets:
    def __init__(self, packets, output):
        self.packets, self.output = Path(packets), Path(output)
        order = json.loads((self.packets/'order.json').read_text(encoding='utf-8'))
        self.groups = [g for g in order['groups'] if (self.packets/g/'manifest.json').exists()]
        self.stores, self.mutex = {}, threading.RLock()

    def store(self, g):
        if g not in self.groups: raise ValueError('Unknown group')
        with self.mutex:
            if g not in self.stores: self.stores[g] = rs.ReviewStore(self.packets/g, self.output/g)
            return self.stores[g]

    def clip(self, g):
        if g not in self.groups: raise ValueError('Unknown group')
        info = self.packets/g/'clip.json'
        if not info.exists(): return None, 0.0
        return self.packets/g/'clip.webm', json.loads(info.read_text(encoding='utf-8'))['offset_s']

    def progress(self):
        rows = []
        for g in self.groups:
            n = len(json.loads((self.packets/g/'manifest.json').read_text(encoding='utf-8'))['images'])
            done, head = 0, self.output/g/'reviewer_2'/'head.json'
            if head.exists():
                rev = json.loads(head.read_text(encoding='utf-8'))['revision']
                review = json.loads((head.parent/'revisions'/f'{rev}.json').read_text(encoding='utf-8'))['review']
                done = sum(f['review_status'] == 'complete' for f in review['frames'])
            rows.append(dict(group=g, frames=n, complete_1=0, complete_2=done, second_annotator=True))
        return rows


class Handler(rs.Handler):
    def do_GET(self):
        if not self.valid_host(): return self.json_response(403, {'error': 'Invalid host'})
        u = urlparse(self.path); q = parse_qs(u.query); P = self.server.packets
        try:
            if u.path == '/api/groups':
                return self.json_response(200, {'groups': P.progress(), 'second_annotator_groups': P.groups})
            if u.path == '/api/session':
                g = q.get('group', [''])[0]
                if q.get('reviewer', [''])[0] != '2': return self.json_response(403, {'error': '이 도구는 주석자 2 전용입니다.'})
                st = P.store(g); _, off = P.clip(g)
                defaults = {str(im['source_frame_index']): dict(shot_or_replay_transition=False) for im in st.manifest['images']}
                return self.json_response(200, {**st.load('2'), 'manifest': st.manifest, 'group': g, 'defaults': defaults,
                                                'video_offset_s': off, 'second_annotator_subset': True, 'csrf': self.server.csrf})
            m = re.fullmatch(r'/images/([GV]\d\d)/(\d{5,7}\.png)', u.path)
            if m:
                path = P.store(m[1]).images.get(m[2])
            elif u.path == '/video':
                path, _ = P.clip(q.get('group', [''])[0])
                if path is None: return self.json_response(404, {'error': 'No clip (still images)'})
                return self.media(path)
            else:
                names = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css', '/lucide.js': 'lucide.js'}
                name = names.get(u.path); path = HERE/name if name else None
            if path is None or not path.is_file(): return self.json_response(404, {'error': 'Not found'})
            data = path.read_bytes()
            t = {'.png': 'image/png', '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8'}.get(path.suffix, 'text/css; charset=utf-8')
            self.headers_for(200, t, len(data)); self.end_headers(); self.wfile.write(data)
        except (ValueError, KeyError, TypeError):
            self.json_response(400, {'error': 'Invalid group/session or stored review'})

    def media(self, path):
        size = path.stat().st_size; start, end, status = 0, size - 1, 200
        if self.headers.get('Range'):
            m = re.fullmatch(r'bytes=(\d+)-(\d*)', self.headers['Range'])
            if not m: return self.json_response(416, {'error': 'Unsupported range'})
            start = int(m[1]); end = min(int(m[2]) if m[2] else size - 1, size - 1)
            if not 0 <= start <= end < size: return self.json_response(416, {'error': 'Invalid range'})
            status = 206
        self.headers_for(status, 'video/webm', end - start + 1); self.send_header('Accept-Ranges', 'bytes')
        if status == 206: self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        try:
            with path.open('rb') as s:
                s.seek(start); left = end - start + 1
                while left:
                    b = s.read(min(65536, left))
                    if not b: break
                    self.wfile.write(b); left -= len(b)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_POST(self):
        origin = f'http://127.0.0.1:{self.server.server_port}'
        if not self.valid_host() or self.headers.get('Origin') != origin or self.headers.get('X-Review-CSRF') != self.server.csrf:
            return self.json_response(403, {'error': 'Request origin/token rejected'})
        if self.path != '/api/save': return self.json_response(404, {'error': 'Not found'})
        try:
            n = int(self.headers.get('Content-Length', '0'))
            if not 0 < n <= 1_000_000 or self.headers.get_content_type() != 'application/json': raise ValueError('size/type')
            d = json.loads(self.rfile.read(n))
            if d['reviewer'] != '2': raise ValueError('slot')
            self.json_response(200, self.server.packets.store(d['group']).save('2', d['review'], d['expected_revision']))
        except rs.Conflict:
            self.json_response(409, {'error': '다른 창의 저장 내용과 충돌했습니다. 현재 작업을 내보낸 뒤 다시 불러오세요.'})
        except (ValueError, KeyError, TypeError, AttributeError):
            self.json_response(400, {'error': '입력 검증 실패: 선수 식별, 좌표, 미검토 항목과 주석자 ID를 확인하세요.'})


def alive(pid):
    if sys.platform != 'win32':
        try: os.kill(pid, 0); return True
        except OSError: return False
    import ctypes
    k = ctypes.windll.kernel32; h = k.OpenProcess(0x1000, False, pid)
    if not h: return False
    code = ctypes.c_ulong(); ok = k.GetExitCodeProcess(h, ctypes.byref(code)); k.CloseHandle(h)
    return bool(ok) and code.value == 259


def main():
    root = HERE.parent
    a = argparse.ArgumentParser()
    a.add_argument('--packets', type=Path, default=root/'packets'); a.add_argument('--output', type=Path, default=root/'annotations')
    a.add_argument('--port', type=int, default=8795); a.add_argument('--no-browser', action='store_true')
    x = a.parse_args(); x.output.mkdir(parents=True, exist_ok=True)
    lock, state = x.output/'.annotator2_server.lock', x.output/'annotator2_server_state.json'
    if lock.exists():
        pid = int(lock.read_text(encoding='ascii').strip() or 0)
        if pid and alive(pid) and state.exists():
            url = json.loads(state.read_text(encoding='utf-8'))['url']
            print('이미 실행 중입니다. 브라우저를 다시 엽니다:', url); webbrowser.open(url); return
        lock.unlink()
    with lock.open('x', encoding='ascii') as s: s.write(str(os.getpid()))
    server = None
    try:
        for port in range(x.port, x.port + 10):
            try: server = ThreadingHTTPServer(('127.0.0.1', port), Handler); break
            except OSError: continue
        if server is None: raise RuntimeError('No free port')
        server.packets, server.csrf = Packets(x.packets, x.output), secrets.token_urlsafe(32)
        url = f'http://127.0.0.1:{server.server_port}'
        state.write_bytes(rs.encoded({'pid': os.getpid(), 'port': server.server_port, 'url': url}))
        print(f'2차 검토 도구: {url}\n저장 위치: {x.output}\n작업 중에는 이 창을 닫지 마세요. 끝나면 닫으면 됩니다.', flush=True)
        if not x.no_browser: webbrowser.open(url)
        server.serve_forever()
    finally:
        if server: server.server_close()
        lock.unlink()


if __name__ == '__main__':
    main()
