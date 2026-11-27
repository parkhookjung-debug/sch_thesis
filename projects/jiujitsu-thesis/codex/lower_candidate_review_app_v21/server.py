"""Separate v21 store; reuse authenticated loopback media routes, not v15 answers."""
import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import secrets
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from small_expert_review_app.server import Conflict, read, sha
from lower_owner_review_app_v15.server import Handler, ExclusiveHTTPServer
from lower_candidate_review_v21 import blank, canonical, packet_id, validate


class Store:
    def __init__(self, packet, output, qa=False):
        self.packet_path, self.output, self.qa = Path(packet), Path(output), qa
        self.packet = read(self.packet_path/'packet.json')
        raw = dict(self.packet); ident = raw.pop('packet_id')
        if packet_id(raw) != ident or self.packet['purpose'] != 'training_development_not_evaluation':
            raise ValueError('Invalid training packet')
        for f in self.packet['frames']:
            if sha(self.packet_path/'frames'/(f['key']+'.png')) != f['image_sha256']:
                raise ValueError('Image changed')
        for m in self.packet['media'].values():
            if sha(self.packet_path/m['video']) != m['sha256']:
                raise ValueError('Video changed')
        self.output.mkdir(parents=True, exist_ok=True)
        self.mutex = threading.RLock()
        access = self.output/'access.json'
        if not access.exists():
            with access.open('xb') as stream:
                stream.write(canonical(dict(store_id=secrets.token_hex(16), qa=qa,
                    tokens={s:secrets.token_urlsafe(32) for s in ('1','2')})))
        self.access = read(access)
        if self.access['qa'] != qa:
            raise ValueError('QA/human separation')
        for slot in ('1','2'):
            (self.directory(slot)/'revisions').mkdir(parents=True, exist_ok=True)
            if not (self.directory(slot)/'head.json').exists():
                self.commit(slot, blank(self.packet, slot, qa), None)
            self.load(slot)

    def directory(self, slot):
        if slot not in ('1','2'):
            raise ValueError('Invalid slot')
        return self.output/('reviewer_'+slot)

    def load(self, slot):
        with self.mutex:
            rev = read(self.directory(slot)/'head.json')['revision']
            if not isinstance(rev,str) or not re.fullmatch('[0-9a-f]{64}',rev):
                raise ValueError('Revision identity')
            path = self.directory(slot)/'revisions'/(rev+'.json')
            if sha(path) != rev:
                raise ValueError('Revision changed')
            data = read(path)
            status = validate(data['review'], self.packet, slot, self.qa)
            return dict(revision=rev, review=data['review'], saved_at=data['saved_at'], validation=status)

    def commit(self, slot, review, parent):
        validate(review, self.packet, slot, self.qa)
        data = canonical(dict(parent_revision=parent, saved_at=datetime.now(timezone.utc).isoformat(), review=review))
        rev = hashlib.sha256(data).hexdigest(); folder = self.directory(slot)
        with (folder/'revisions'/(rev+'.json')).open('xb') as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        temp = folder/'head.tmp'
        with temp.open('wb') as stream:
            stream.write(canonical(dict(revision=rev))); stream.flush(); os.fsync(stream.fileno())
        os.replace(temp, folder/'head.json')
        return self.load(slot)

    def save(self, slot, review, expected):
        with self.mutex:
            old = self.load(slot)
            if old['revision'] != expected:
                raise Conflict()
            if review == old['review']:
                return old
            return self.commit(slot, review, expected)

    def evaluation(self):
        return dict(status='model_assisted_training_collection', metrics=None)


def make_server(store, port):
    server = ExclusiveHTTPServer(('127.0.0.1', port), Handler)
    server.store, server.assets, server.csrf = store, Path(__file__).parent, secrets.token_urlsafe(32)
    return server


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--packet', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--port', type=int, default=8821); p.add_argument('--qa', action='store_true')
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True); lock = a.output/'.server.lock'
    with lock.open('x') as stream:
        stream.write(str(os.getpid()))
    server = None
    try:
        store = Store(a.packet, a.output, a.qa)
        for port in range(a.port, a.port+20):
            try:
                server = make_server(store, port); break
            except OSError:
                continue
        if server is None:
            raise RuntimeError('No free port')
        base = f'http://127.0.0.1:{server.server_port}'
        (a.output/'server_state.json').write_bytes(canonical(dict(pid=os.getpid(), port=server.server_port,
            store_id=store.access['store_id'], qa=a.qa,
            urls={s:f'{base}/?reviewer={s}#access={t}' for s,t in store.access['tokens'].items()})))
        print(base, flush=True); server.serve_forever()
    finally:
        if server:
            server.server_close()
        lock.unlink(missing_ok=True)
