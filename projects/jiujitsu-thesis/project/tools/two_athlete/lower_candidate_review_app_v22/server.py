"""v22 model-first correction UI; original v21 packet and answers stay unchanged."""
import argparse
import os
from pathlib import Path
import secrets
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from lower_candidate_review_app_v21.server import Store
from lower_owner_review_app_v15.server import Handler,ExclusiveHTTPServer
from lower_candidate_review_v21 import canonical


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--port',type=int,default=8822);p.add_argument('--qa',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);lock=a.output/'.server.lock'
    with lock.open('x') as stream:stream.write(str(os.getpid()))
    server=None
    try:
        store=Store(a.packet,a.output,a.qa)
        if store.packet.get('workflow')!='model_first_correction_v22':raise ValueError('Correction packet required')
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
