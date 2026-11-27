"""Run by the user (replaces apply_scene_fix_v84.py). For every group that already has annotator-1 data:
  - shot_or_replay_transition: "있음"(True) or empty -> "없음"(False)   (user decision 2026-10-08: "모든 장면에 없음")
  - position_name: fill ONLY empty values with the group default (entanglement groups -> other_entanglement,
    comparison groups -> non_entanglement, ViCoS by official label). Existing choices (e.g. fifty_fifty) are kept unless
    --overwrite-position is given.
Joint coordinates / occlusion levels are never touched. Writes through the running annotation server (new revision,
history kept). First copies every affected store to archive/backup_<time>_apply_defaults_v85. Afterwards press 새로고침 in the tool.
Usage:  .venv\\Scripts\\python.exe -B tools\\two_athlete\\apply_defaults_v85.py [--overwrite-position]"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent/'review_app_v85'))
from multi_server import frame_defaults   # same default rule as the v85 tool

ROOT = Path('D:/Assign/JIUJITSU')
STORE = ROOT/'data/annotations/eval_v79'
B = json.loads((STORE/'multi_server_state.json').read_text(encoding='utf-8'))['url'] if (STORE/'multi_server_state.json').exists() else 'http://127.0.0.1:8765'


def get(path): return json.load(urllib.request.urlopen(B + path))


def main(overwrite):
    groups = [g['group'] for g in get('/api/groups')['groups'] if (STORE/g['group']/'reviewer_1'/'head.json').exists()]
    backup = ROOT/'archive'/f"backup_{datetime.now():%Y%m%d_%H%M%S}_apply_defaults_v85"
    for g in groups: shutil.copytree(STORE/g, backup/g)
    print('backup:', backup)
    total_t = total_p = 0
    for g in groups:
        s = get(f'/api/session?group={g}&reviewer=1'); doc = s['review']; nt = np_ = 0
        d = s.get('defaults') or frame_defaults(g, s['manifest'])   # v81 server has no defaults field
        for f in doc['frames']:
            if f['shot_or_replay_transition'] is not False: f['shot_or_replay_transition'] = False; nt += 1
            want = d[str(f['source_frame_index'])]['position_name']
            if (not f['position_name']) or (overwrite and f['position_name'] != want): f['position_name'] = want; np_ += 1
        if nt or np_:
            req = urllib.request.Request(B + '/api/save', method='POST',
                                         data=json.dumps(dict(group=g, reviewer='1', review=doc, expected_revision=s['revision'])).encode(),
                                         headers={'Content-Type': 'application/json', 'Origin': B, 'X-Review-CSRF': s['csrf']})
            urllib.request.urlopen(req)
        chk = get(f'/api/session?group={g}&reviewer=1')['review']['frames']
        bad_t = sum(f['shot_or_replay_transition'] is not False for f in chk); empty_p = sum(not f['position_name'] for f in chk)
        total_t += nt; total_p += np_
        print(f'{g}: 장면 전환 변경 {nt}, 자세 채움 {np_} | 확인: 장면 전환이 "없음"이 아닌 프레임 {bad_t}, 자세 빈칸 {empty_p}')
    print(f'완료: 장면 전환 {total_t}개, 자세 {total_p}개 변경. 이제 브라우저 도구에서 새로고침을 누르세요.')


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--overwrite-position', action='store_true')
    main(a.parse_args().overwrite_position)
