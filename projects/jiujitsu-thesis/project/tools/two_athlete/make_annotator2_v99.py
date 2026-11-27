"""v99: independent second-annotator subset for the hold-out set G71-G80 (the hold-out tool only allows annotator 2 on G10/G11/G15/G21).
Selection (fixed here, seed 99, from frame lists only - no labels, no model output looked at): for every group 1 test keyframe
(the athlete-pick frame is excluded), plus a 2nd test keyframe for 5 randomly chosen groups = 15 frames.
Bundle = the v89 annotator-2 app (make_annotator2_v89.build with its paths pointed here): NO annotator-1 data, NO model output.
On this PC: 2차검토_시작_v99.bat (store data/annotations/annotator2_v99, port 8795). Other PC: dist/annotator2_v99.zip (with Python).
Usage (.venv): python make_annotator2_v99.py select | build"""
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import make_annotator2_v89 as M

PK = ROOT/'data/derived/two_athlete/holdout_v96/packets'
SEL = ROOT/'data/annotations/annotator2_selection_v99.json'


def select():
    if SEL.exists(): raise SystemExit(f'{SEL} exists (selection is fixed once)')
    rng = random.Random(99); frames = {}
    groups = sorted(p.name for p in PK.iterdir() if (p/'manifest.json').exists())
    tests = {g: [im['source_frame_index'] for im in json.loads((PK/g/'manifest.json').read_text(encoding='utf-8'))['images']][1:] for g in groups}
    two = set(rng.sample(groups, 5))
    for g in groups: frames[g] = sorted(rng.sample(tests[g], 2 if g in two else 1))
    SEL.write_text(json.dumps(dict(schema='annotator2-selection-v99', seed=99, rule='hold-out G71-G80: 1 random test keyframe per group (pick frame excluded) + 1 more for 5 random groups',
                                   frames=frames), ensure_ascii=False, indent=1), encoding='utf-8')
    print(sum(len(v) for v in frames.values()), 'frames', frames)


def build():
    M.SRC = PK; M.SEL = SEL; M.DIST = ROOT/'dist/annotator2_v99'
    M.README = M.README.replace('v89', 'v99').replace('안내서_v89.md', '안내서_v89.md (같은 규칙, 홀드아웃 15장)')
    M.build(with_python=True, make_zip=True)


if __name__ == '__main__':
    {'select': select, 'build': build}[sys.argv[1]]()
