"""v113 prep (.venv): k* L0 lower-body points (own / opponent) per athlete for the simulated correction clicks (start frame only).
Output followup10_v113/points/<subset>/<g>.json; also copies the v111 prompt files to followup10_v113/prompts (read-only reuse)."""
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import eval_v101_method as M

F9 = M.D/'followup9_v111'; F10 = M.D/'followup10_v113'
LOW = ('left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle')


def main():
    for ds in ('dev', 'holdout'):
        ann = M.load(ds)[0]; (F10/'points'/ds).mkdir(parents=True, exist_ok=True); (F10/'prompts'/ds).mkdir(parents=True, exist_ok=True)
        for pf in sorted((F9/'prompts'/ds).glob('*.json')):
            d = json.loads(pf.read_text(encoding='utf-8')); g = d['group']
            if g in {f'G{i}' for i in range(81, 200)}: raise SystemExit('G81+ must not be read')
            shutil.copy(pf, F10/'prompts'/ds/pf.name)
            f = next(x for x in ann[g]['frames'] if x['source_frame_index'] == d['kstar'])
            P = {}
            for a in f['athletes']:
                P[a['athlete_id']] = [a['keypoints'][n]['xy'] for n in LOW if a['keypoints'].get(n, {}).get('occlusion') == 'L0' and a['keypoints'][n].get('xy')]
            (F10/'points'/ds/f'{g}.json').write_text(json.dumps(dict(group=g, frame=d['kstar'], L0=P)), encoding='utf-8')
    print('ok')


if __name__ == '__main__':
    main()
