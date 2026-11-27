"""Run by the user: set shot_or_replay_transition -> False for the 28 frames listed in docs/scene_flag_fix_v84.md.
Writes through the running annotation server's save API (new revision; history kept), only that field changes.
Requires the annotation tool (정답표시_시작.bat) to be running. Afterwards press 새로고침 (reload) in the browser tool.
Backup of the stores: archive/backup_20261008_v84scene/."""
import json
import urllib.request

B = 'http://127.0.0.1:8765'
FRAMES = json.load(open('D:/Assign/JIUJITSU/data/derived/two_athlete/eval_v84_interim/results.json', encoding='utf-8'))['interim']['transition_overridden_in_memory']
by = {}
for g, i in FRAMES: by.setdefault(g, set()).add(i)
ok = 0
for g, idx in sorted(by.items()):
    s = json.load(urllib.request.urlopen(f'{B}/api/session?group={g}&reviewer=1'))
    doc = s['review']; n = 0
    for f in doc['frames']:
        if f['source_frame_index'] in idx and f['shot_or_replay_transition'] is True:
            f['shot_or_replay_transition'] = False; n += 1
    if n:
        req = urllib.request.Request(f'{B}/api/save', method='POST',
                                     data=json.dumps(dict(group=g, reviewer='1', review=doc, expected_revision=s['revision'])).encode(),
                                     headers={'Content-Type': 'application/json', 'Origin': B, 'X-Review-CSRF': s['csrf']})
        urllib.request.urlopen(req)
    check = json.load(urllib.request.urlopen(f'{B}/api/session?group={g}&reviewer=1'))['review']['frames']
    still = [f['source_frame_index'] for f in check if f['source_frame_index'] in idx and f['shot_or_replay_transition'] is not False]
    ok += len(idx) - len(still)
    print(g, 'changed', n, 'remaining_yes', still)
print('frames now "없음":', ok, '/', len(FRAMES))
