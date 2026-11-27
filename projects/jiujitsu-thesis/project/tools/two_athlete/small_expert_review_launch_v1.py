"""Launch the review server without a terminal window; never stop an existing server."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request,urlopen
from small_expert_review_app.server import read


def launch(project,port):
    project=Path(project).resolve();output=project/'data/annotations/small_expert_review_v1'
    packet=project/'data/derived/two_athlete/small_expert_review_packet_v1'
    server=project/'tools/two_athlete/small_expert_review_app/server.py'
    python=project/'.venv-maskpose/Scripts/python.exe'
    output.mkdir(parents=True,exist_ok=True);state_path=output/'server_state.json'
    if (output/'.server.lock').exists():
        state=read(state_path);base=f"http://127.0.0.1:{state['port']}"
        token=state['urls']['1'].split('#access=')[1]
        with urlopen(Request(base+'/api/session',headers={'X-Review-Slot':'1','X-Review-Access':token}),timeout=3) as r:
            if r.status!=200:raise RuntimeError('Existing server did not pass session check')
        return state
    # DETACHED_PROCESS prevents inherited terminal handles from holding the calling tool open.
    flags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0
    with (output/'stdout.log').open('ab') as stdout,(output/'stderr.log').open('ab') as stderr:
        process=subprocess.Popen([str(python),'-u',str(server),'--packet',str(packet),'--output',str(output),'--port',str(port)],
            stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,close_fds=True,creationflags=flags,cwd=str(project))
    for _ in range(60):
        if process.poll() is not None:raise RuntimeError('Server exited; inspect stderr.log')
        if state_path.exists():
            state=read(state_path)
            try:
                base=f"http://127.0.0.1:{state['port']}";token=state['urls']['1'].split('#access=')[1]
                with urlopen(Request(base+'/api/session',headers={'X-Review-Slot':'1','X-Review-Access':token}),timeout=1) as r:
                    if r.status==200:return state
            except OSError:pass
        time.sleep(.2)
    raise RuntimeError('Server startup timeout; inspect stderr.log')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--port',type=int,default=8770)
    a=p.parse_args();print(launch(a.project,a.port)['urls'])
