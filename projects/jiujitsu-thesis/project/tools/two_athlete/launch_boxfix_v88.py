"""One-click box repair tool (v88). Foreground server (closing the window stops it); opens the browser; reuses a live server."""
import json
from pathlib import Path
import subprocess
import sys
import webbrowser

from launch_eval_all_v81 import alive
import box_fix_v88 as BF

BF.FIXES.mkdir(parents=True, exist_ok=True)
lock = BF.FIXES/'.boxfix_server.lock'
if lock.exists():
    pid = int(lock.read_text(encoding='ascii').strip() or 0)
    if pid and alive(pid):
        url = json.loads((BF.FIXES/'boxfix_server_state.json').read_text(encoding='utf-8'))['url']
        print('이미 실행 중입니다:', url); webbrowser.open(url); sys.exit(0)
    lock.unlink()
print('박스 수정 도구를 시작합니다. 작업 중에는 이 창을 닫지 마세요.', flush=True)
subprocess.run([sys.executable, '-B', str(Path(__file__).with_name('boxfix_app_v88')/'boxfix_server.py')])
