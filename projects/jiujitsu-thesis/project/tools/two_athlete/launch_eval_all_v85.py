"""One-click annotation for all groups (v85 app with prefilled defaults). Starts one local server (foreground; closing this window stops it)
and opens the browser. If a server is already running, just reopens the browser. Stale locks left by a closed
window are cleared only when their recorded process is no longer alive. Storage = data/annotations/eval_v79/<group>."""
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import webbrowser

ROOT = Path('D:/Assign/JIUJITSU')
PACKETS = ROOT/'data/derived/two_athlete/eval_keyframes_v79/packets'
OUT = ROOT/'data/annotations/eval_v79'
SERVER = ROOT/'tools/two_athlete/review_app_v85/multi_server.py'


def alive(pid):
    if sys.platform != 'win32':
        import os
        try: os.kill(pid, 0); return True
        except OSError: return False
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
    if not h: return False
    code = ctypes.c_ulong()
    ok = k.GetExitCodeProcess(h, ctypes.byref(code)); k.CloseHandle(h)
    return bool(ok) and code.value == 259          # STILL_ACTIVE


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    multi = OUT/'.multi_server.lock'
    if multi.exists():
        pid = int(multi.read_text(encoding='ascii').strip() or 0)
        if pid and alive(pid):
            state = json.loads((OUT/'multi_server_state.json').read_text(encoding='utf-8'))
            print('이미 실행 중입니다. 브라우저를 다시 엽니다:', state['url'])
            webbrowser.open(state['url']); return
        cleared = 0
        for gl in OUT.glob('*/.server.lock'):
            if gl.read_text(encoding='ascii').strip() == str(pid): gl.unlink(); cleared += 1
        multi.unlink()
        print(f'이전 창이 닫히며 남은 잠금 {cleared + 1}개를 정리했습니다(주석 내용은 그대로).')
    for gl in OUT.glob('*/.server.lock'):
        pid = gl.read_text(encoding='ascii').strip()
        if pid.isdigit() and not alive(int(pid)):
            gl.unlink(); print(f'종료된 단일 그룹 도구의 잠금 정리: {gl.parent.name}')
    print('정답 표시 도구를 시작합니다. 작업 중에는 이 창을 닫지 마세요. 끝나면 이 창을 닫으면 됩니다.', flush=True)
    subprocess.run([sys.executable, '-B', str(SERVER), '--packets', str(PACKETS), '--output', str(OUT)])


if __name__ == '__main__':
    main()
