"""Detached local launch without changing any existing reviewer server."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request,urlopen
from small_expert_review_app.server import read


def session(state):
    base=f'http://127.0.0.1:{state["port"]}';token=state['urls']['1'].split('#access=')[1]
    with urlopen(Request(base+'/api/session',headers={'X-Review-Slot':'1','X-Review-Access':token}),timeout=2) as r:
        if r.status!=200:raise RuntimeError('Session unavailable')
        import json
        if json.load(r)['store_id']!=state['store_id']:raise RuntimeError('Wrong server')


def launch(packet,output,port,python):
    packet,output=packet.resolve(),output.resolve();output.mkdir(parents=True,exist_ok=True);statepath=output/'server_state.json'
    if (output/'.server.lock').exists():
        state=read(statepath);session(state);return state
    flags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0
    with (output/'stdout.log').open('ab') as out,(output/'stderr.log').open('ab') as err:
        proc=subprocess.Popen([str(python),'-u',str(Path(__file__).with_name('heel_setup_interval_server_v1.py')),
            '--packet',str(packet),'--output',str(output),'--port',str(port)],stdin=subprocess.DEVNULL,
            stdout=out,stderr=err,close_fds=True,creationflags=flags,cwd=str(Path(__file__).parent))
    for _ in range(80):
        if proc.poll() is not None:raise RuntimeError('Server exited: see stderr.log')
        if statepath.exists():
            state=read(statepath)
            try:session(state);return state
            except OSError:pass
        time.sleep(.2)
    raise RuntimeError('Startup timeout')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--port',type=int,default=8790);p.add_argument('--python',type=Path,default=Path(sys.executable));a=p.parse_args()
    print(launch(a.packet,a.output,a.port,a.python)['urls'])
