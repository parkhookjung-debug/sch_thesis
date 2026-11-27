"""Detached local launch without changing any existing reviewer server."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request,urlopen
from small_expert_review_app.server import read


def process_alive(pid):
    if type(pid) is not int or pid<=0:raise ValueError('Invalid server PID')
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:
            if ctypes.get_last_error()==87:return False
            return None
        try:
            code=wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)):return None
            return code.value==259
        finally:kernel.CloseHandle(handle)
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False
    except PermissionError:return None


def recover_stale_lock(output,state):
    lock=output/'.server.lock';raw=lock.read_bytes()
    pid=int(raw.decode('ascii').strip())
    if pid!=state['pid']:raise RuntimeError('Lock and state differ; refusing recovery')
    if process_alive(pid) is not False:raise RuntimeError('Server process is active or unverifiable; refusing duplicate launch')
    access=read(output/'access.json')
    if access['store_id']!=state['store_id']:raise RuntimeError('Different annotation store')
    if lock.read_bytes()!=raw:raise RuntimeError('Lock changed during recovery')
    lock.unlink()


def session(state):
    base=f'http://127.0.0.1:{state["port"]}';token=state['urls']['1'].split('#access=')[1]
    with urlopen(Request(base+'/api/session',headers={'X-Review-Slot':'1','X-Review-Access':token}),timeout=2) as r:
        if r.status!=200:raise RuntimeError('Session unavailable')
        import json
        if json.load(r)['store_id']!=state['store_id']:raise RuntimeError('Wrong server')


def launch(packet,output,port,python):
    packet,output=packet.resolve(),output.resolve();output.mkdir(parents=True,exist_ok=True);statepath=output/'server_state.json'
    if (output/'.server.lock').exists():
        state=read(statepath)
        try:session(state);return state
        except OSError:recover_stale_lock(output,state)
    previous_state=statepath.read_bytes() if statepath.exists() else None
    flags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0
    with (output/'stdout.log').open('ab') as out,(output/'stderr.log').open('ab') as err:
        command=[str(python),'-u',str(Path(__file__).with_name('heel_setup_interval_server_v1.py')),
            '--packet',str(packet),'--output',str(output),'--port',str(port)]
        options=dict(stdin=subprocess.DEVNULL,stdout=out,stderr=err,close_fds=True,cwd=str(Path(__file__).parent))
        # Escape a transient parent job when Windows permits it; still launch hidden.
        try:proc=subprocess.Popen(command,creationflags=flags|(subprocess.CREATE_BREAKAWAY_FROM_JOB if os.name=='nt' else 0),**options)
        except OSError as error:
            if os.name!='nt' or error.winerror!=5:raise
            proc=subprocess.Popen(command,creationflags=flags,**options)
    for _ in range(80):
        if proc.poll() is not None:raise RuntimeError('Server exited: see stderr.log')
        if statepath.exists():
            if statepath.read_bytes()==previous_state:time.sleep(.2);continue
            state=read(statepath)
            try:session(state);return state
            except OSError:pass
        time.sleep(.2)
    raise RuntimeError('Startup timeout')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--port',type=int,default=8790);p.add_argument('--python',type=Path,default=Path(sys.executable));a=p.parse_args()
    print(launch(a.packet,a.output,a.port,a.python)['urls'])
