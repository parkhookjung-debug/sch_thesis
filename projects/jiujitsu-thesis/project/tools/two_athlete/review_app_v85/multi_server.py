"""v85 (= v81 + prefilled defaults: transition=no, position by group condition): one loopback server for all v79 packets (same per-group storage/validator as review_app_v79).
Storage: <output>/<group>/reviewer_{1,2}/... exactly as the single-group v79 tool, so eval_v80 reads it unchanged.
Model output is never served."""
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_server as rs   # ReviewStore, Conflict, Handler, encoded, sha (v79 schema validator inside)

SECOND = ('G10', 'G11', 'G15', 'G21')
META = Path('D:/Assign/JIUJITSU/data/derived/two_athlete/segment_selection_v76/group_meta_v82.json')
ENTANGLED_VICOS = ('5050_guard', 'half_guard1', 'half_guard2')


def frame_defaults(g, manifest):
    """Suggested (editable) defaults: transition=False; position by group condition (ViCoS by official label)."""
    cond = json.loads(META.read_text(encoding='utf-8'))['groups'].get(g, {}).get('condition')
    out = {}
    for im in manifest['images']:
        if cond == 'vicos_live_sparring':
            pos = 'other_entanglement' if im.get('official_position') in ENTANGLED_VICOS else 'non_entanglement'
        else:
            pos = 'other_entanglement' if cond == 'leg_entanglement' else 'non_entanglement'
        out[str(im['source_frame_index'])] = dict(shot_or_replay_transition=False, position_name=pos)
    return out


class Multi:
    def __init__(self, packets, output):
        self.packets, self.output = Path(packets), Path(output)
        self.groups = sorted(p.name for p in self.packets.iterdir() if (p/'manifest.json').exists() and (p/'packet_v79.json').exists())
        self.stores, self.video_ok, self.mutex = {}, {}, threading.RLock()

    def store(self, g):
        if g not in self.groups: raise ValueError('Unknown group')
        with self.mutex:
            if g not in self.stores:
                self.stores[g] = rs.ReviewStore(self.packets/g, self.output/g)
            return self.stores[g]

    def video(self, g):
        if g not in self.groups: raise ValueError("Unknown group")
        info = json.loads((self.packets/g/'packet_v79.json').read_text(encoding='utf-8'))
        if not info.get('video_path'): raise ValueError('No source video for this group (still images)')
        path = Path(info['video_path'])
        with self.mutex:
            if g not in self.video_ok:
                self.video_ok[g] = rs.sha(path) == self.store(g).manifest['source_sha256']
        if not self.video_ok[g]: raise ValueError('Video source hash mismatch')
        return path

    def progress(self):
        rows = []
        for g in self.groups:
            row = dict(group=g, second_annotator=g in SECOND, frames=len(json.loads((self.packets/g/'manifest.json').read_text(encoding='utf-8'))['images']))
            for slot in ('1', '2'):
                head = self.output/g/f'reviewer_{slot}'/'head.json'
                done = 0
                if head.exists():
                    rev = json.loads(head.read_text(encoding='utf-8'))['revision']
                    review = json.loads((head.parent/'revisions'/f'{rev}.json').read_text(encoding='utf-8'))['review']
                    done = sum(f['review_status'] == 'complete' for f in review['frames'])
                row[f'complete_{slot}'] = done
            rows.append(row)
        return rows


class Handler(rs.Handler):
    def do_GET(self):
        if not self.valid_host():
            return self.json_response(403, {'error': 'Invalid host'})
        parsed = urlparse(self.path); q = parse_qs(parsed.query); M = self.server.multi
        try:
            if parsed.path == '/api/groups':
                return self.json_response(200, {'groups': M.progress(), 'second_annotator_groups': list(SECOND)})
            if parsed.path == '/api/session':
                g = q.get('group', [''])[0]; slot = q.get('reviewer', [''])[0]
                if slot == '2' and g not in SECOND:
                    return self.json_response(403, {'error': '주석자 2는 G10, G11, G15, G21만 작업합니다.'})
                st = M.store(g)
                return self.json_response(200, {**st.load(slot), 'manifest': st.manifest, 'group': g, 'defaults': frame_defaults(g, st.manifest),
                                                'second_annotator_subset': g in SECOND, 'csrf': self.server.csrf})
            m = re.fullmatch(r'/images/([GV]\d\d)/(\d{5,7}\.png)', parsed.path)
            if m:
                path = M.store(m[1]).images.get(m[2])
            elif parsed.path == '/video':
                self.server.video_path = M.video(q.get('group', [''])[0])
                return self.video()
            else:
                names = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css', '/lucide.js': 'lucide.js'}
                name = names.get(parsed.path)
                path = self.server.assets/name if name else None
            if path is None or not path.is_file():
                return self.json_response(404, {'error': 'Not found'})
            data = path.read_bytes()
            self.headers_for(200, 'image/png' if path.suffix == '.png' else ('text/html; charset=utf-8' if path.suffix == '.html' else
                             'text/javascript; charset=utf-8' if path.suffix == '.js' else 'text/css; charset=utf-8'), len(data))
            self.end_headers(); self.wfile.write(data)
        except (ValueError, KeyError, TypeError):
            self.json_response(400, {'error': 'Invalid group/session or stored review'})

    def do_POST(self):
        origin = f'http://127.0.0.1:{self.server.server_port}'
        if (not self.valid_host() or self.headers.get('Origin') != origin or self.headers.get('X-Review-CSRF') != self.server.csrf):
            return self.json_response(403, {'error': 'Request origin/token rejected'})
        if self.path != '/api/save':
            return self.json_response(404, {'error': 'Not found'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 1_000_000 or self.headers.get_content_type() != 'application/json':
                raise ValueError('Invalid payload size/type')
            data = json.loads(self.rfile.read(length)); g = data['group']
            if data['reviewer'] == '2' and g not in SECOND: raise ValueError('Annotator 2 group restriction')
            self.json_response(200, self.server.multi.store(g).save(data['reviewer'], data['review'], data['expected_revision']))
        except rs.Conflict:
            self.json_response(409, {'error': '다른 창의 저장 내용과 충돌했습니다. 현재 작업을 내보낸 뒤 다시 불러오세요.'})
        except (ValueError, KeyError, TypeError, AttributeError):
            self.json_response(400, {'error': '입력 검증 실패: 선수 식별, 좌표, 미검토 항목과 주석자 ID를 확인하세요.'})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--packets', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--port', type=int, default=8765); p.add_argument('--no-browser', action='store_true')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    multi = Multi(a.packets, a.output)
    busy = [g for g in multi.groups if (a.output/g/'.server.lock').exists()]
    if busy: raise RuntimeError(f'Single-group tool still holds a lock for {busy}; stop it first (launch_eval_v79.py <group> --stop)')
    lock = a.output/'.multi_server.lock'
    with lock.open('x', encoding='ascii') as s: s.write(str(os.getpid()))
    locks = []
    server = None
    try:
        for g in multi.groups:   # block single-group tools on the same stores while this server runs
            (a.output/g).mkdir(parents=True, exist_ok=True)
            gl = a.output/g/'.server.lock'
            with gl.open('x', encoding='ascii') as s: s.write(str(os.getpid()))
            locks.append(gl)
        for port in range(a.port, a.port+10):
            try:
                server = ThreadingHTTPServer(('127.0.0.1', port), Handler); break
            except OSError:
                continue
        if server is None: raise RuntimeError('No free port')
        server.multi, server.assets, server.csrf = multi, Path(__file__).parent, secrets.token_urlsafe(32)
        url = f'http://127.0.0.1:{server.server_port}'
        (a.output/'multi_server_state.json').write_bytes(rs.encoded({'pid': os.getpid(), 'port': server.server_port, 'url': url}))
        print(f'정답 표시 도구: {url}  (이 창을 닫으면 종료됩니다)', flush=True)
        if not a.no_browser: webbrowser.open(url)
        server.serve_forever()
    finally:
        if server: server.server_close()
        for gl in locks:
            try: gl.unlink()
            except FileNotFoundError: pass
        lock.unlink()


if __name__ == '__main__':
    main()
