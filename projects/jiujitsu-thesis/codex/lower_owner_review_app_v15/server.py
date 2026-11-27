"""Authenticated raw-only annotation with append-only human/QA stores separated."""
import argparse
from datetime import datetime,timezone
import hashlib
import os
from pathlib import Path
import re
import secrets
import socket
import sys
import threading
from urllib.parse import urlparse
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from small_expert_review_app.server import Handler as BaseHandler,Conflict,read,sha
from lower_owner_reference_v15 import blank,canonical,packet_id,validate
from http.server import ThreadingHTTPServer


class Store:
    def __init__(self,packet,output,qa=False):
        self.packet_path=Path(packet);self.output=Path(output);self.qa=qa;self.mutex=threading.RLock()
        self.packet=read(self.packet_path/'packet.json');raw=dict(self.packet);ident=raw.pop('packet_id')
        if packet_id(raw)!=ident:raise ValueError('Packet hash mismatch')
        for f in self.packet['frames']:
            if sha(self.packet_path/'frames'/(f['key']+'.png'))!=f['image_sha256']:raise ValueError('Image hash mismatch')
        for media in self.packet['media'].values():
            if sha(self.packet_path/media['video'])!=media['sha256']:raise ValueError('Video changed')
        self.output.mkdir(parents=True,exist_ok=True)
        access=self.output/'access.json'
        if not access.exists():
            with access.open('xb') as stream:stream.write(canonical(dict(store_id=secrets.token_hex(16),
                 qa=qa,tokens={s:secrets.token_urlsafe(32) for s in ('1','2')})))
        self.access=read(access)
        if self.access['qa']!=qa:raise ValueError('QA/human store cannot be mixed')
        for slot in ('1','2'):
            folder=self.directory(slot);(folder/'revisions').mkdir(parents=True,exist_ok=True)
            if not (folder/'head.json').exists():self.commit(slot,blank(self.packet,slot,qa),None)
            self.load(slot)

    def directory(self,slot):
        if slot not in ('1','2'):raise ValueError('Invalid reviewer')
        return self.output/('reviewer_'+slot)

    def load(self,slot):
        with self.mutex:
            rev=read(self.directory(slot)/'head.json')['revision']
            if not isinstance(rev,str) or not re.fullmatch('[0-9a-f]{64}',rev):raise ValueError('Invalid revision')
            path=self.directory(slot)/'revisions'/(rev+'.json')
            if sha(path)!=rev:raise ValueError('Revision hash mismatch')
            data=read(path);status=validate(data['review'],self.packet,slot,self.qa)
            return dict(revision=rev,review=data['review'],saved_at=data['saved_at'],validation=status)

    def commit(self,slot,review,parent):
        validate(review,self.packet,slot,self.qa)
        raw=canonical(dict(parent_revision=parent,saved_at=datetime.now(timezone.utc).isoformat(),review=review))
        rev=hashlib.sha256(raw).hexdigest();folder=self.directory(slot)
        with (folder/'revisions'/(rev+'.json')).open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        temp=folder/'head.tmp'
        with temp.open('wb') as stream:stream.write(canonical(dict(revision=rev)));stream.flush();os.fsync(stream.fileno())
        os.replace(temp,folder/'head.json');return self.load(slot)

    def save(self,slot,review,expected):
        with self.mutex:
            old=self.load(slot)
            if old['revision']!=expected:raise Conflict()
            if old['review']==review:return old
            return self.commit(slot,review,expected)

    def evaluation(self):return dict(status='human_reference_collection_only',metrics=None)


class Handler(BaseHandler):
    def send_header(self,key,value):
        if key=='Content-Security-Policy':value=value.replace("media-src 'self';","media-src 'self' blob:;")
        return super().send_header(key,value)

    def do_POST(self):
        if self.path=='/api/shutdown' and self.server.store.qa:
            origin=f'http://127.0.0.1:{self.server.server_port}'
            if (not self.host_ok() or not self.role() or self.headers.get('Origin')!=origin or
                self.headers.get('X-Review-CSRF')!=self.server.csrf):return self.send(403,dict(error='QA shutdown rejected'))
            self.send(200,dict(qa_stopped=True));threading.Thread(target=self.server.shutdown,daemon=True).start();return
        return super().do_POST()

    def do_GET(self):
        if not self.host_ok():return self.send(403,dict(error='Invalid host'))
        path=urlparse(self.path).path
        if path.startswith('/video/'):
            if not self.role():return self.send(403,dict(error='Access rejected'))
            case=path.removeprefix('/video/');media=self.server.store.packet['media'].get(case)
            if not media:return self.send(404,dict(error='Not found'))
            self.stream_video(self.server.store.packet_path/media['video']);return
        if path.startswith('/images/') and not self.role():return self.send(403,dict(error='Access rejected'))
        return super().do_GET()

    def stream_video(self,path):
        size=path.stat().st_size;start,end,status=0,size-1,200
        if self.headers.get('Range'):
            match=re.fullmatch(r'bytes=(\d+)-(\d*)',self.headers['Range'])
            if not match:return self.send(416,dict(error='Unsupported range'))
            start=int(match[1]);end=min(int(match[2]) if match[2] else size-1,size-1)
            if not 0<=start<=end<size:return self.send(416,dict(error='Invalid range'))
            status=206
        self.send_response(status);self.send_header('Content-Type','video/mp4')
        self.send_header('Content-Length',str(end-start+1));self.send_header('Accept-Ranges','bytes')
        self.send_header('Cache-Control','no-store');self.send_header('Referrer-Policy','no-referrer')
        self.send_header('X-Content-Type-Options','nosniff')
        if status==206:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.end_headers()
        try:
            with path.open('rb') as f:
                f.seek(start);remaining=end-start+1
                while remaining:
                    data=f.read(min(65536,remaining))
                    if not data:break
                    self.wfile.write(data);remaining-=len(data)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass


class ExclusiveHTTPServer(ThreadingHTTPServer):
    allow_reuse_address=False
    def server_bind(self):
        if os.name=='nt':self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        super().server_bind()


def make_server(store,port):
    server=ExclusiveHTTPServer(('127.0.0.1',port),Handler)
    server.store=store;server.assets=Path(__file__).parent;server.csrf=secrets.token_urlsafe(32)
    return server


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--port',type=int,default=8810);p.add_argument('--qa',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);lock=a.output/'.server.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    server=None
    try:
        store=Store(a.packet,a.output,a.qa)
        for port in range(a.port,a.port+20):
            try:server=make_server(store,port);break
            except OSError:continue
        if server is None:raise RuntimeError('No available port')
        base=f'http://127.0.0.1:{server.server_port}'
        (a.output/'server_state.json').write_bytes(canonical(dict(pid=os.getpid(),port=server.server_port,
            store_id=store.access['store_id'],qa=a.qa,urls={s:f'{base}/?reviewer={s}#access={t}' for s,t in store.access['tokens'].items()})))
        print(base,flush=True);server.serve_forever()
    finally:
        if server:server.server_close()
        lock.unlink(missing_ok=True)
