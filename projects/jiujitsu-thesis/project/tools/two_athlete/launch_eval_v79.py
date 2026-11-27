"""Open or stop the v79 evaluation annotation tool for one group.
  python launch_eval_v79.py G10            -> starts the local tool; open the printed http://127.0.0.1:<port>
  python launch_eval_v79.py G10 --stop     -> stops that group's tool and clears its lock (annotations are kept)
Annotations are saved under data/annotations/eval_v79/<group>; choose 주석자 1 or 2 inside the tool."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path('D:/Assign/JIUJITSU')
p = argparse.ArgumentParser(); p.add_argument('group'); p.add_argument('--port', type=int, default=8765); p.add_argument('--stop', action='store_true')
a = p.parse_args()
packet = ROOT/'data/derived/two_athlete/eval_keyframes_v79/packets'/a.group
out = ROOT/'data/annotations/eval_v79'/a.group
if a.stop:
    state = out/'server_state.json'
    if state.exists():
        pid = json.loads(state.read_text(encoding='utf-8'))['pid']
        q = subprocess.run(['powershell', '-NoProfile', '-Command',
                            f"(Get-CimInstance Win32_Process -Filter \"ProcessId={pid}\").CommandLine"], capture_output=True, text=True)
        if 'review_app_v79' in q.stdout:
            subprocess.run(['powershell', '-NoProfile', '-Command', f'Stop-Process -Id {pid} -Force'], check=True)
            print(f'stopped pid {pid}')
        else:
            print(f'pid {pid} is not running this tool; nothing stopped')
    lock = out/'.server.lock'
    if lock.exists(): lock.unlink(); print('lock cleared (saved revisions untouched)')
    sys.exit(0)
info = json.loads((packet/'packet_v79.json').read_text(encoding='utf-8'))
print('2차 주석 대상 그룹' if info.get('second_annotator') else '1차 주석 전용 그룹', flush=True)
subprocess.run([sys.executable, '-B', str(ROOT/'tools/two_athlete/review_app_v79/launch_review.py'), '--packet', str(packet),
                '--output', str(out), '--video', info['video_path'], '--port', str(a.port)], check=True)
