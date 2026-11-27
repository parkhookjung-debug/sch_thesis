"""One-click judgement tool (v86). Foreground server (closing this window stops it), opens the browser.
If already running, reopens the browser. Clears a stale lock only when its recorded process is dead."""
import json
from pathlib import Path
import subprocess
import sys
import webbrowser

from launch_eval_all_v81 import alive

ROOT = Path('D:/Assign/JIUJITSU')
OUT = ROOT/'data/annotations/judge_v86'
PACKETS = ROOT/'data/derived/two_athlete/eval_keyframes_v79/packets'
SERVER = ROOT/'tools/two_athlete/judge_app_v86/judge_server.py'

OUT.mkdir(parents=True, exist_ok=True)
lock = OUT/'.judge_server.lock'
if lock.exists():
    pid = int(lock.read_text(encoding='ascii').strip() or 0)
    if pid and alive(pid):
        url = json.loads((OUT/'judge_server_state.json').read_text(encoding='utf-8'))['url']
        print('이미 실행 중입니다. 브라우저를 다시 엽니다:', url); webbrowser.open(url); sys.exit(0)
    lock.unlink(); print('이전 창이 닫히며 남은 잠금을 정리했습니다(판정 내용은 그대로).')
print('정답 판정 도구를 시작합니다. 작업 중에는 이 창을 닫지 마세요.', flush=True)
subprocess.run([sys.executable, '-B', str(SERVER), '--packets', str(PACKETS), '--output', str(OUT)])
