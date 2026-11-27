"""Open the v96 hold-out set (G71-G80) in the same annotation app as 정답표시_시작.bat (review_app_v85), but with its own
packets and its own store (data/annotations/holdout_v96), port 8805. Only the scene-transition field is prefilled ("none");
position is NOT prefilled and no model output is ever shown or stored. Closing the console window stops the server."""
import json
from pathlib import Path
import sys
import webbrowser

ROOT = Path('D:/Assign/JIUJITSU')
sys.path.insert(0, str(ROOT/'tools/two_athlete/review_app_v85')); sys.path.insert(0, str(ROOT/'tools/two_athlete'))
import multi_server as ms

PACKETS = ROOT/'data/derived/two_athlete/holdout_v96/packets'
OUT = ROOT/'data/annotations/holdout_v96'


def transition_only(g, manifest):
    return {str(im['source_frame_index']): dict(shot_or_replay_transition=False) for im in manifest['images']}


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    extra = ['--no-browser'] if '--no-browser' in sys.argv else []
    ms.frame_defaults = transition_only
    OUT.mkdir(parents=True, exist_ok=True)
    state = OUT/'multi_server_state.json'; lock = OUT/'.multi_server.lock'
    if lock.exists():
        from launch_eval_all_v85 import alive
        pid = int(lock.read_text(encoding='ascii').strip() or 0)
        if pid and alive(pid) and state.exists():
            url = json.loads(state.read_text(encoding='utf-8'))['url']; print('이미 실행 중입니다. 브라우저를 다시 엽니다:', url); webbrowser.open(url); return
        for gl in OUT.glob('*/.server.lock'):
            if gl.read_text(encoding='ascii').strip() == str(pid): gl.unlink()
        lock.unlink(); print('이전 창이 남긴 잠금을 정리했습니다(정답 내용은 그대로).')
    sys.argv = ['multi_server', '--packets', str(PACKETS), '--output', str(OUT), '--port', '8805'] + extra
    print('홀드아웃(새 그룹 G71-G80) 정답 표시 도구를 시작합니다. 작업 중에는 이 창을 닫지 마세요.', flush=True)
    ms.main()


if __name__ == '__main__':
    main()
