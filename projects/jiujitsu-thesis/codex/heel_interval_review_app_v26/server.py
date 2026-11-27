"""Separate interval store on the existing authenticated append-only server."""
import argparse
import os
from pathlib import Path
import secrets
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from lower_owner_review_app_v15.server import Store as BaseStore,Handler,ExclusiveHTTPServer
from heel_interval_v26 import blank,canonical,packet_id,validate
from heel_setup_geometry_probe_v1 import read,sha


class Store(BaseStore):
    def __init__(self,packet,output,qa=False):
        # BaseStore's persistence implementation is reused, but its schema hooks are task-specific.
        import threading
        self.packet_path=Path(packet);self.output=Path(output);self.qa=qa;self.mutex=threading.RLock()
        self.packet=read(self.packet_path/'packet.json');raw=dict(self.packet);ident=raw.pop('packet_id')
        if packet_id(raw)!=ident:raise ValueError('Packet hash mismatch')
        for f in self.packet['frames']:
            if sha(self.packet_path/'frames'/(f['key']+'.png'))!=f['image_sha256']:raise ValueError('Poster changed')
        for m in self.packet['media'].values():
            if sha(self.packet_path/m['video'])!=m['sha256']:raise ValueError('Video changed')
        self.output.mkdir(parents=True,exist_ok=True);access=self.output/'access.json'
        if not access.exists():
            with access.open('xb') as f:f.write(canonical(dict(store_id=secrets.token_hex(16),qa=qa,
                packet_id=ident,tokens={s:secrets.token_urlsafe(32) for s in ('1','2')})))
        self.access=read(access)
        if self.access['qa']!=qa or self.access['packet_id']!=ident:raise ValueError('Different store purpose or packet')
        for slot in ('1','2'):
            folder=self.directory(slot);(folder/'revisions').mkdir(parents=True,exist_ok=True)
            if not (folder/'head.json').exists():self.commit(slot,blank(self.packet,slot,qa),None)
            self.load(slot)

    def load(self,slot):
        import re
        with self.mutex:
            rev=read(self.directory(slot)/'head.json')['revision']
            if not isinstance(rev,str) or not re.fullmatch('[0-9a-f]{64}',rev):raise ValueError('Invalid revision')
            path=self.directory(slot)/'revisions'/(rev+'.json')
            if sha(path)!=rev:raise ValueError('Revision changed')
            data=read(path);status=validate(data['review'],self.packet,slot,self.qa)
            return dict(revision=rev,review=data['review'],saved_at=data['saved_at'],validation=status)

    def commit(self,slot,review,parent):
        # Task-specific validation precedes the same append-only revision/atomic head format.
        from datetime import datetime,timezone
        import hashlib
        validate(review,self.packet,slot,self.qa)
        raw=canonical(dict(parent_revision=parent,saved_at=datetime.now(timezone.utc).isoformat(),review=review))
        rev=hashlib.sha256(raw).hexdigest();folder=self.directory(slot)
        with (folder/'revisions'/(rev+'.json')).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        temp=folder/'head.tmp'
        with temp.open('wb') as f:f.write(canonical(dict(revision=rev)));f.flush();os.fsync(f.fileno())
        os.replace(temp,folder/'head.json');return self.load(slot)

    def evaluation(self):return dict(status='development_interval_annotation_only',metrics=None)


def main():
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--port',type=int,default=8826);p.add_argument('--qa',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);lock=a.output/'.server.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    server=None
    try:
        store=Store(a.packet,a.output,a.qa)
        for port in range(a.port,a.port+20):
            try:server=ExclusiveHTTPServer(('127.0.0.1',port),Handler);break
            except OSError:continue
        if server is None:raise RuntimeError('No available port')
        server.store,server.assets,server.csrf=store,Path(__file__).parent,secrets.token_urlsafe(32)
        base=f'http://127.0.0.1:{server.server_port}'
        (a.output/'server_state.json').write_bytes(canonical(dict(pid=os.getpid(),port=server.server_port,
            store_id=store.access['store_id'],qa=a.qa,urls={s:f'{base}/?reviewer={s}#access={t}' for s,t in store.access['tokens'].items()})))
        print(base,flush=True);server.serve_forever()
    finally:
        if server:server.server_close()
        lock.unlink(missing_ok=True)


if __name__=='__main__':main()
