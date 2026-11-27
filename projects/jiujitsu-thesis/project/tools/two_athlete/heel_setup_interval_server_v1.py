"""Raw-only interval review; independent slots, immutable history, optimistic saves."""
import argparse
import copy
from datetime import datetime,timezone
import hashlib
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import re
import secrets
import threading
from small_expert_review_app.server import Handler,Conflict,read,sha
from heel_setup_video_v1 import blank_review,validate_review,interval_reference,canonical,packet_id


class Store:
    def __init__(self,packet,output):
        self.packet_path,self.output=Path(packet),Path(output);self.packet=read(self.packet_path/'packet.json')
        original=copy.deepcopy(self.packet);ident=original.pop('packet_id')
        if packet_id(original)!=ident:raise ValueError('Packet integrity failure')
        for row in self.packet['frames']:
            if sha(self.packet_path/'frames'/f"{row['key']}.png")!=row['image_sha256']:raise ValueError('Raw image changed')
        if sha(self.packet_path/'context.mp4')!=self.packet['context_sha256']:raise ValueError('Video changed')
        self.mutex=threading.RLock();self.output.mkdir(parents=True,exist_ok=True)
        metadata=self.output/'access.json'
        if not metadata.exists():
            with metadata.open('xb') as f:f.write(canonical(dict(packet_id=ident,store_id=secrets.token_hex(16),tokens={s:secrets.token_urlsafe(32) for s in ('1','2')})))
        self.access=read(metadata)
        if self.access['packet_id']!=ident:raise ValueError('Annotations belong to another packet')
        for s in ('1','2'):
            d=self.directory(s);(d/'revisions').mkdir(parents=True,exist_ok=True)
            if not (d/'head.json').exists():self.commit(s,blank_review(self.packet,s),None)
            self.load(s)

    def directory(self,slot):
        if slot not in ('1','2'):raise ValueError('Invalid slot')
        return self.output/f'reviewer_{slot}'

    def load(self,slot):
        with self.mutex:
            d=self.directory(slot);rev=read(d/'head.json')['revision']
            if not isinstance(rev,str) or not re.fullmatch('[0-9a-f]{64}',rev):raise ValueError('Invalid revision')
            path=d/'revisions'/f'{rev}.json'
            if sha(path)!=rev:raise ValueError('Review integrity failure')
            c=read(path);v=validate_review(c['review'],self.packet,slot)
            return dict(revision=rev,review=c['review'],saved_at=c['saved_at'],validation=v)

    def commit(self,slot,review,parent):
        validate_review(review,self.packet,slot)
        raw=canonical(dict(parent_revision=parent,saved_at=datetime.now(timezone.utc).isoformat(),review=review))
        rev=hashlib.sha256(raw).hexdigest();d=self.directory(slot)
        with (d/'revisions'/f'{rev}.json').open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        tmp=d/'head.tmp'
        with tmp.open('wb') as f:f.write(canonical(dict(revision=rev)));f.flush();os.fsync(f.fileno())
        os.replace(tmp,d/'head.json');return self.load(slot)

    def save(self,slot,review,expected):
        with self.mutex:
            old=self.load(slot)
            if old['revision']!=expected:raise Conflict()
            if old['review']==review:return old
            return self.commit(slot,review,expected)

    def evaluation(self):
        with self.mutex:
            result=interval_reference(self.packet,self.load('1')['review'],self.load('2')['review'])
            return dict(status=result['status'],metrics=None)


def make_server(store,port):
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler);server.store=store
    server.assets=Path(__file__).parent/'heel_setup_interval_app';server.csrf=secrets.token_urlsafe(32)
    return server


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--port',type=int,default=8790);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    lock=a.output/'.server.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    server=None
    try:
        store=Store(a.packet,a.output)
        for port in range(a.port,a.port+10):
            try:server=make_server(store,port);break
            except OSError:continue
        if server is None:raise RuntimeError('No available port')
        base=f'http://127.0.0.1:{server.server_port}'
        (a.output/'server_state.json').write_bytes(canonical(dict(pid=os.getpid(),port=server.server_port,
            store_id=store.access['store_id'],urls={s:f'{base}/?reviewer={s}#access={t}' for s,t in store.access['tokens'].items()})))
        print(base,flush=True);server.serve_forever()
    finally:
        if server:server.server_close()
        lock.unlink(missing_ok=True)
