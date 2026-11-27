"""Detached loopback server, automatic free-port choice, no existing process killed."""
import argparse
import os
from pathlib import Path
import subprocess
import time
from urllib.request import Request,urlopen
from heel_setup_geometry_probe_v1 import read


def launch(server,python,packet,output,port=8810,qa=False):
    server,python,packet,output=(Path(p).resolve() for p in (server,python,packet,output));output.mkdir(parents=True,exist_ok=True)
    state_path=output/'server_state.json'
    def health(state):
        if state['qa']!=qa:raise ValueError('QA/human mismatch')
        token=state['urls']['1'].split('#access=')[1]
        with urlopen(Request(f"http://127.0.0.1:{state['port']}/api/session",headers={'X-Review-Slot':'1','X-Review-Access':token}),timeout=2) as r:
            return r.status==200
    if (output/'.server.lock').exists():
        state=read(state_path)
        if health(state):return state
        raise RuntimeError('Existing server unavailable; preserve lock and investigate')
    command=[str(python),'-B','-u',str(server),'--packet',str(packet),'--output',str(output),'--port',str(port)]
    if qa:command.append('--qa')
    flags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0
    with (output/'stdout.log').open('ab') as stdout,(output/'stderr.log').open('ab') as stderr:
        proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,
                              close_fds=True,creationflags=flags,cwd=str(server.parent))
    for _ in range(100):
        if proc.poll() is not None:raise RuntimeError('Server exited; inspect stderr.log')
        if state_path.exists():
            state=read(state_path)
            try:
                if health(state):return state
            except OSError:pass
        time.sleep(.15)
    raise RuntimeError('Startup timeout; inspect logs')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--qa',action='store_true');p.add_argument('--qa-output',type=Path);a=p.parse_args()
    root=Path('D:/Assign/JIUJITSU');stage=Path(__file__).parent
    if a.qa:
        state=launch(stage/'lower_owner_review_app_v15/server.py',root/'.venv-maskpose/Scripts/python.exe',
             stage/'output/lower_owner_packet_v15',a.qa_output or stage/'output/lower_owner_qa_v15',port=8915,qa=True)
    else:
        state=launch(root/'tools/two_athlete/lower_owner_review_app_v15/server.py',root/'.venv-maskpose/Scripts/python.exe',
             root/'data/derived/two_athlete/lower_owner_packet_v15',root/'data/annotations/lower_owner_v15')
    print(state['urls'])
