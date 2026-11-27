"""Local, versioned user feedback for the cached upper-identity experiment."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
from http.server import ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import secrets
import sys
import threading
from urllib.parse import urlparse

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'review_app'))
from review_server import Handler as BaseHandler, Conflict, encoded, read, sha
from torso_temporal import validate_progress

METHODS = ('full_control', 'upper_motion', 'upper_appearance')
JOINTS = {'nose': 0, 'neck': 1, 'right_shoulder': 2, 'left_shoulder': 5,
          'right_hip': 8, 'right_knee': 9, 'right_ankle': 10,
          'left_hip': 11, 'left_knee': 12, 'left_ankle': 13}


def load_packet(root):
    root = Path(root).resolve()
    base = root/'data/derived/two_athlete'
    observations, experiment = base/'torso_temporal_observations_v1', base/'upper_identity_v1'
    for folder in (observations, experiment):
        p = read(folder/'progress.json')
        validate_progress(folder, p)
        if p['status'] != 'complete':
            raise ValueError('Completed experiment required')
    packet = dict(schema=1, source_hashes={p.name: sha(p/'progress.json') for p in (observations, experiment)},
                  methods=list(METHODS), joints=list(JOINTS), clips=[], frames=[], ground_truth=False)
    images, videos = {}, {}
    for clip, video in enumerate(('msa-iDEgKUs', 'goucySLD3Os')):
        receipt = read(root/'data/derived/video_batch_v1'/video/'receipt.json')
        path = Path(receipt['source_path'])
        if sha(path) != receipt['source_sha256']:
            raise ValueError('Source video changed')
        videos[str(clip)] = path
        packet['clips'].append(dict(id=clip, video=video, source_sha256=receipt['source_sha256'],
                                     labels={'A': '빨간 상의', 'B': '검은 상의'} if clip == 0 else {'A': '노란 상의', 'B': '검정·흰 상의'}))
    for i in range(42):
        obs = read(observations/f'frame_{i:03d}.json')
        result = read(experiment/f'frame_{i:03d}.json')
        image = observations/obs['image']
        with Image.open(image) as pic:
            width, height = pic.size
        images[str(i)] = image
        seed = read(observations/f'frame_{i//21*21:03d}.json')['seeds']
        points = [p for s in seed for p in s['xy_openpose18'] if p is not None]
        crop = [max(0, min(p[0] for p in points)-90), max(0, min(p[1] for p in points)-90),
                min(width, max(p[0] for p in points)+90), min(height, max(p[1] for p in points)+90)]
        models = {}
        for method in METHODS:
            tracks = []
            for row, state in enumerate(result['states'][method]):
                col = state['candidate_index']
                candidate = seed[row] if state['seed_only'] else (obs['candidates'][col] if col is not None else None)
                observed = state.get('observed_upper', {str(j): state['upper'][k] for k, j in enumerate((1, 2, 5))}
                                     if candidate else {})
                xy, support = {}, {}
                for name, j in JOINTS.items():
                    if j in (0, 1, 2, 5):
                        xy[name] = observed.get(str(j))
                        support[name] = 'upper_observed'
                    else:
                        xy[name] = candidate['xy_openpose18'][j] if candidate else None
                        side = name.split('_')[0]
                        support[name] = 'chain_candidate' if side in state['supported_legs'] else 'withheld'
                tracks.append(dict(target='AB'[row], decision=state.get('decision', 'seed'), xy=xy, support=support))
            models[method] = tracks
        packet['frames'].append(dict(index=i, clip=obs['clip'], frame=obs['frame'], pts_s=obs['pts_s'],
                                     width=width, height=height, crop=crop, image_sha256=sha(image), models=models))
    packet['packet_id'] = hashlib.sha256(encoded(packet)).hexdigest()
    return packet, images, videos


def blank_feedback(packet):
    def athlete():
        return dict(identity='unreviewed', prediction_owner=None,
                    points={j: dict(visibility='unreviewed', xy=None) for j in JOINTS})
    return dict(schema=1, packet_id=packet['packet_id'], not_ground_truth=True, model_assisted=True,
                reviews={str(f['index']): {m: dict(athletes={a: athlete() for a in 'AB'}, notes='')
                                         for m in METHODS} for f in packet['frames']})


def validate(value, packet):
    template = blank_feedback(packet)
    if not isinstance(value, dict) or set(value) != set(template):
        raise ValueError('Invalid feedback schema')
    for key in ('schema', 'packet_id', 'not_ground_truth', 'model_assisted'):
        if type(value[key]) is not type(template[key]) or value[key] != template[key]:
            raise ValueError('Immutable provenance changed')
    if set(value['reviews']) != set(template['reviews']):
        raise ValueError('Invalid frame set')
    for frame in packet['frames']:
        methods = value['reviews'][str(frame['index'])]
        if set(methods) != set(METHODS):
            raise ValueError('Invalid method set')
        for review in methods.values():
            if set(review) != {'athletes', 'notes'} or not isinstance(review['notes'], str) or len(review['notes']) > 2000:
                raise ValueError('Invalid note')
            if set(review['athletes']) != {'A', 'B'}:
                raise ValueError('Invalid athlete set')
            for athlete in review['athletes'].values():
                if set(athlete) != {'identity', 'prediction_owner', 'points'}:
                    raise ValueError('Invalid athlete schema')
                if athlete['identity'] not in ('unreviewed', 'correct', 'wrong_athlete', 'missing', 'uncertain'):
                    raise ValueError('Invalid identity decision')
                if athlete['prediction_owner'] not in (None, 'A', 'B', 'neither', 'uncertain'):
                    raise ValueError('Invalid ownership correction')
                if athlete['identity'] != 'wrong_athlete' and athlete['prediction_owner'] is not None:
                    raise ValueError('Ownership correction requires wrong identity')
                if set(athlete['points']) != set(JOINTS):
                    raise ValueError('Invalid joint set')
                for point in athlete['points'].values():
                    if set(point) != {'visibility', 'xy'} or point['visibility'] not in ('unreviewed', 'visible', 'occluded', 'out_of_frame', 'uncertain'):
                        raise ValueError('Invalid point state')
                    if point['visibility'] == 'visible':
                        xy = point['xy']
                        if (not isinstance(xy, list) or len(xy) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in xy)
                                or not 0 <= xy[0] < frame['width'] or not 0 <= xy[1] < frame['height']):
                            raise ValueError('Point outside original image')
                    elif point['xy'] is not None:
                        raise ValueError('Unobserved point must have null coordinates')


class Store:
    def __init__(self, packet, output):
        self.packet, self.output = packet, Path(output).resolve()
        self.mutex = threading.RLock()
        (self.output/'revisions').mkdir(parents=True, exist_ok=True)
        if not (self.output/'head.json').exists():
            self.commit(blank_feedback(packet), None)
        self.load()

    def load(self):
        with self.mutex:
            revision = read(self.output/'head.json')['revision']
            if not re.fullmatch('[0-9a-f]{64}', revision):
                raise ValueError('Invalid revision')
            path = self.output/'revisions'/f'{revision}.json'
            if sha(path) != revision:
                raise ValueError('Revision integrity failure')
            record = read(path)
            validate(record['feedback'], self.packet)
            return dict(revision=revision, feedback=record['feedback'], saved_at=record['saved_at'])

    def commit(self, feedback, parent):
        validate(feedback, self.packet)
        record = dict(parent_revision=parent, saved_at=datetime.now(timezone.utc).isoformat(), feedback=feedback)
        data = encoded(record)
        revision = hashlib.sha256(data).hexdigest()
        with (self.output/'revisions'/f'{revision}.json').open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        with (self.output/'head.tmp').open('wb') as stream:
            stream.write(encoded(dict(revision=revision)))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(self.output/'head.tmp', self.output/'head.json')
        return self.load()

    def save(self, feedback, expected):
        with self.mutex:
            current = self.load()
            if current['revision'] != expected:
                raise Conflict('Newer revision exists')
            validate(feedback, self.packet)
            if feedback == current['feedback']:
                return current
            return self.commit(copy.deepcopy(feedback), expected)


class Handler(BaseHandler):
    def do_GET(self):
        if not self.valid_host():
            return self.json_response(403, {'error': 'Invalid host'})
        path = urlparse(self.path).path
        try:
            if path == '/api/session':
                return self.json_response(200, dict(**self.server.store.load(), packet=self.server.store.packet, csrf=self.server.csrf))
            if path.startswith('/video/'):
                video = self.server.videos.get(path.removeprefix('/video/'))
                if video is None:
                    return self.json_response(404, {'error': 'Unknown clip'})
                return self.video_file(video)
            if path.startswith('/images/'):
                file = self.server.images.get(path.removeprefix('/images/'))
            else:
                names = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css', '/lucide.js': 'lucide.js'}
                name = names.get(path)
                file = self.server.assets/name if name else None
            if file is None or not file.is_file():
                return self.json_response(404, {'error': 'Not found'})
            data = file.read_bytes()
            self.headers_for(200, mimetypes.guess_type(file.name)[0] or 'application/octet-stream', len(data))
            self.end_headers()
            self.wfile.write(data)
        except (ValueError, KeyError, TypeError):
            self.json_response(400, {'error': 'Stored data validation failed'})

    def video_file(self, path):
        size, status = path.stat().st_size, 200
        start, end = 0, size-1
        header = self.headers.get('Range')
        if header:
            match = re.fullmatch(r'bytes=(\d+)-(\d*)', header)
            if not match:
                return self.json_response(416, {'error': 'Unsupported range'})
            start, end = int(match[1]), min(int(match[2]) if match[2] else size-1, size-1)
            if not 0 <= start <= end < size:
                return self.json_response(416, {'error': 'Invalid range'})
            status = 206
        self.headers_for(status, 'video/mp4', end-start+1)
        self.send_header('Accept-Ranges', 'bytes')
        if status == 206:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        try:
            with path.open('rb') as stream:
                stream.seek(start)
                remaining = end-start+1
                while remaining:
                    block = stream.read(min(65536, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_POST(self):
        origin = f'http://127.0.0.1:{self.server.server_port}'
        if not self.valid_host() or self.headers.get('Origin') != origin or self.headers.get('X-Review-CSRF') != self.server.csrf:
            return self.json_response(403, {'error': 'Request origin/token rejected'})
        if self.path != '/api/save':
            return self.json_response(404, {'error': 'Not found'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 1_000_000 or self.headers.get_content_type() != 'application/json':
                raise ValueError('Invalid request size/type')
            body = json.loads(self.rfile.read(length))
            result = self.server.store.save(body['feedback'], body['expected_revision'])
            self.json_response(200, result)
        except Conflict:
            self.json_response(409, {'error': '다른 창의 저장본과 충돌했습니다. 현재 내용을 내보낸 뒤 저장본을 다시 불러오세요.'})
        except (ValueError, KeyError, TypeError, AttributeError):
            self.json_response(400, {'error': '피드백 형식 또는 좌표를 확인하세요.'})


def make_server(packet, images, videos, output, port):
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.store = Store(packet, output)
    server.images, server.videos, server.assets = images, videos, Path(__file__).parent
    server.csrf = secrets.token_urlsafe(32)
    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output/'.server.lock'
    with lock.open('x', encoding='ascii') as stream:
        stream.write(str(os.getpid()))
    server = None
    try:
        packet, images, videos = load_packet(args.root)
        for port in range(args.port, args.port+10):
            try:
                server = make_server(packet, images, videos, args.output, port)
                break
            except OSError as error:
                if getattr(error, 'winerror', None) != 10048 and error.errno != 98:
                    raise
        if server is None:
            raise RuntimeError('No free port')
        (args.output/'server_state.json').write_bytes(encoded(dict(pid=os.getpid(), port=server.server_port,
                                                                 url=f'http://127.0.0.1:{server.server_port}')))
        print(f'Review ready: http://127.0.0.1:{server.server_port}', flush=True)
        server.serve_forever()
    finally:
        if server:
            server.server_close()
        lock.unlink()


if __name__ == '__main__':
    main()
