"""Raw-only loopback review; separate access tokens and append-only reviewer history."""
import argparse
import copy
from datetime import datetime,timezone
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import sys
import threading
from urllib.parse import urlparse
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from small_expert_review_v1 import blank,canonical,evaluate,packet_id,validate


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


class Conflict(Exception):pass


class Store:
    def __init__(self,packet,output):
        self.packet_path,self.output=Path(packet),Path(output)
        self.packet=read(self.packet_path/'packet.json');original=copy.deepcopy(self.packet)
        ident=original.pop('packet_id')
        if packet_id(original)!=ident:raise ValueError('Packet hash mismatch')
        for f in self.packet['frames']:
            if sha(self.packet_path/'frames'/f"{f['key']}.png")!=f['image_sha256']:raise ValueError('Image hash mismatch')
        if sha(self.packet_path/'predictions.json')!=self.packet['predictions_sha256']:raise ValueError('Prediction hash mismatch')
        if sha(self.packet_path/'context.mp4')!=self.packet['context_sha256']:raise ValueError('Context hash mismatch')
        self.predictions=read(self.packet_path/'predictions.json');self.mutex=threading.RLock()
        self.output.mkdir(parents=True,exist_ok=True)
        metadata=self.output/'access.json'
        if not metadata.exists():
            with metadata.open('xb') as f:f.write(canonical(dict(store_id=secrets.token_hex(16),tokens={s:secrets.token_urlsafe(32) for s in ('1','2')})))
        self.access=read(metadata)
        for s in ('1','2'):
            d=self.directory(s);(d/'revisions').mkdir(parents=True,exist_ok=True)
            if not (d/'head.json').exists():self.commit(s,blank(self.packet,s),None)
            self.load(s)

    def directory(self,slot):
        if slot not in ('1','2'):raise ValueError('Invalid reviewer')
        return self.output/f'reviewer_{slot}'

    def load(self,slot):
        with self.mutex:
            d=self.directory(slot);rev=read(d/'head.json')['revision']
            if not isinstance(rev,str) or not re.fullmatch('[0-9a-f]{64}',rev):raise ValueError('Invalid revision')
            path=d/'revisions'/f'{rev}.json'
            if sha(path)!=rev:raise ValueError('Revision integrity failure')
            commit=read(path);v=validate(commit['review'],self.packet,slot)
            return dict(revision=rev,review=commit['review'],saved_at=commit['saved_at'],validation=v)

    def commit(self,slot,review,parent):
        validate(review,self.packet,slot)
        data=canonical(dict(parent_revision=parent,saved_at=datetime.now(timezone.utc).isoformat(),review=review))
        rev=hashlib.sha256(data).hexdigest();d=self.directory(slot)
        with (d/'revisions'/f'{rev}.json').open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        temporary=d/'head.tmp'
        with temporary.open('wb') as f:f.write(canonical(dict(revision=rev)));f.flush();os.fsync(f.fileno())
        os.replace(temporary,d/'head.json')
        return self.load(slot)

    def save(self,slot,review,expected):
        with self.mutex:
            old=self.load(slot)
            if old['revision']!=expected:raise Conflict()
            validate(review,self.packet,slot)
            if review==old['review']:return old
            return self.commit(slot,review,expected)

    def evaluation(self):
        with self.mutex:
            result=evaluate(self.packet,self.load('1')['review'],self.load('2')['review'],self.predictions)
            # Do not reveal the other reviewer's annotations via aggregate review status.
            return {k:v for k,v in result.items() if k!='frame_details'}


class Handler(BaseHTTPRequestHandler):
    def send(self,status,data,kind='application/json; charset=utf-8'):
        if not isinstance(data,bytes):data=canonical(data)
        self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' blob:; media-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; frame-ancestors 'none'")
        self.end_headers();self.wfile.write(data)

    def host_ok(self):return self.headers.get('Host')==f'127.0.0.1:{self.server.server_port}'
    def role(self):
        slot=self.headers.get('X-Review-Slot','');token=self.headers.get('X-Review-Access','')
        expected=self.server.store.access['tokens'].get(slot)
        return slot if expected and secrets.compare_digest(token,expected) else None

    def do_GET(self):
        if not self.host_ok():return self.send(403,dict(error='Invalid host'))
        path=urlparse(self.path).path;s=self.server.store
        try:
            if path.startswith('/api/'):
                slot=self.role()
                if not slot:return self.send(403,dict(error='Reviewer access rejected'))
                if path=='/api/session':
                    public={k:v for k,v in s.packet.items() if k not in ('predictions_sha256','input_hashes')}
                    return self.send(200,dict(**s.load(slot),packet=public,store_id=s.access['store_id'],csrf=self.server.csrf))
                if path=='/api/evaluation':
                    result=s.evaluation()
                    # Reviewers receive readiness only; model scores stay out of the raw review workflow.
                    return self.send(200,dict(status=result['status'],metrics=None,
                        metrics_ready=result['metrics'] is not None,clinical_warning=None))
                return self.send(404,dict(error='Not found'))
            if path=='/video':return self.video()
            images={f"/images/{f['key']}.png":s.packet_path/'frames'/f"{f['key']}.png" for f in s.packet['frames']}
            assets={'/':'index.html','/app.js':'app.js','/style.css':'style.css','/lucide.js':'lucide.js'}
            target=images.get(path) or (self.server.assets/assets[path] if path in assets else None)
            if target is None or not target.is_file():return self.send(404,dict(error='Not found'))
            self.send(200,target.read_bytes(),mimetypes.guess_type(target.name)[0] or 'application/octet-stream')
        except (ValueError,KeyError,TypeError,AttributeError):self.send(400,dict(error='Stored packet/review validation failed'))

    def video(self):
        path=self.server.store.packet_path/'context.mp4';size=path.stat().st_size;start,end,status=0,size-1,200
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
                f.seek(start);left=end-start+1
                while left:
                    data=f.read(min(left,65536))
                    if not data:break
                    self.wfile.write(data);left-=len(data)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass

    def do_POST(self):
        slot=self.role();origin=f'http://127.0.0.1:{self.server.server_port}'
        if not slot or not self.host_ok() or self.headers.get('Origin')!=origin or self.headers.get('X-Review-CSRF')!=self.server.csrf:
            return self.send(403,dict(error='Origin, access or CSRF rejected'))
        if self.path!='/api/save':return self.send(404,dict(error='Not found'))
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=100000 or self.headers.get_content_type()!='application/json':raise ValueError('Invalid payload')
            payload=json.loads(self.rfile.read(length))
            if payload['review']['reviewer_slot']!=slot:raise ValueError('Different reviewer')
            self.send(200,self.server.store.save(slot,payload['review'],payload['expected_revision']))
        except Conflict:self.send(409,dict(error='다른 창에서 저장했습니다. 작업 내보내기 후 다시 불러오세요.'))
        except (ValueError,KeyError,TypeError,AttributeError):self.send(400,dict(error='입력 검증 실패: 선수 구분·좌표·미검토 항목·검토자 정보를 확인하세요.'))


def make_server(store,port):
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    server.store=store;server.assets=Path(__file__).parent;server.csrf=secrets.token_urlsafe(32)
    return server


def main():
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--port',type=int,default=8770)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);lock=a.output/'.server.lock'
    with lock.open('x',encoding='ascii') as f:f.write(str(os.getpid()))
    server=None
    try:
        store=Store(a.packet,a.output)
        for port in range(a.port,a.port+10):
            try:server=make_server(store,port);break
            except OSError:continue
        if server is None:raise RuntimeError('No available loopback port')
        base=f'http://127.0.0.1:{server.server_port}'
        state=dict(pid=os.getpid(),port=server.server_port,store_id=store.access['store_id'],
            urls={s:f"{base}/?reviewer={s}#access={t}" for s,t in store.access['tokens'].items()})
        (a.output/'server_state.json').write_bytes(canonical(state));print(base,flush=True);server.serve_forever()
    finally:
        if server:server.server_close()
        lock.unlink(missing_ok=True)


if __name__=='__main__':main()
