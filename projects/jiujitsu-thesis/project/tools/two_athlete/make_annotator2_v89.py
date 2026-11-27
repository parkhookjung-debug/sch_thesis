"""Build the v89 second-annotator bundle (dist/annotator2_v89): app + packets restricted to the selected frames
(data/annotations/annotator2_selection_v89.json) + short WebM context clips. The bundle contains NO annotator-1 data
and NO model output (blank templates only). Same bundle runs on this PC (2차검토_시작_v89.bat, store
data/annotations/annotator2_v89) or another PC (zip; store = <bundle>/annotations).
Usage (.venv): python make_annotator2_v89.py [--with-python] [--zip]"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from landmark_review_v79 import blank_review

SRC = ROOT/'data/derived/two_athlete/eval_keyframes_v79/packets'
SEL = ROOT/'data/annotations/annotator2_selection_v89.json'
DIST = ROOT/'dist/annotator2_v89'
APP_FILES = ('server_v89.py', 'review_server.py', 'landmark_review_v79.py', 'tracking_review.py',
             'index.html', 'app.js', 'style.css', 'lucide.js', 'LUCIDE_LICENSE')
PAD_S, MAX_W = 4.0, 854
PY_SKIP = {'site-packages', 'test', 'idlelib', 'tkinter', 'turtledemo', '__pycache__', 'ensurepip', 'lib2to3'}

BAT = r'''@echo off
chcp 65001 > nul
cd /d "%~dp0"
if exist "python\python.exe" (
  "python\python.exe" -B app\server_v89.py
) else (
  where py >nul 2>nul && (py -3 -B app\server_v89.py) || (python -B app\server_v89.py)
)
pause
'''

README = '''2차 검토 v89 (주석자 2 전용)

1) 2차검토_시작.bat 을 더블클릭합니다. 브라우저가 열립니다(안 열리면 검은 창에 나온 주소를 브라우저에 입력).
2) 오른쪽 위 "주석자 ID"에 본인 이니셜을 넣고 시작합니다.
3) 저장은 자동입니다. 결과는 이 폴더의 annotations 폴더에 쌓입니다.
4) 다 끝나면 annotations 폴더를 통째로 압축해서 돌려주세요.
Python이 없는 PC면 python 폴더가 포함된 묶음을 받으세요(또는 python.org에서 Python 3.11 이상 설치).
자세한 안내: 안내서_v89.md
'''


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def clip(video, times, out):
    """WebM (VP8) clip covering all selected frames +-PAD_S; returns offset (s) of clip start in source time."""
    import cv2
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w, h = int(cap.get(3)), int(cap.get(4))
    s, e = max(0, int((min(times) - PAD_S) * fps)), min(n - 1, int((max(times) + PAD_S) * fps))
    scale = min(1.0, MAX_W / w); size = (int(w*scale)//2*2, int(h*scale)//2*2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, s); offset = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 or s / fps
    wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'VP80'), fps, size)
    if not wr.isOpened(): raise RuntimeError('VP8 writer unavailable')
    for _ in range(e - s + 1):
        ok, fr = cap.read()
        if not ok: break
        wr.write(fr if scale == 1.0 else cv2.resize(fr, size, interpolation=cv2.INTER_AREA))
    wr.release(); cap.release()
    return round(offset, 4)


def build(with_python, make_zip):
    sel = json.loads(SEL.read_text(encoding='utf-8'))
    if (DIST/'annotations').exists(): raise RuntimeError(f'{DIST/"annotations"} holds annotations; move it out before rebuilding')
    if DIST.exists(): shutil.rmtree(DIST)
    (DIST/'app').mkdir(parents=True)
    for f in APP_FILES: shutil.copy2(HERE/'annotator2_app_v89'/f, DIST/'app'/f)
    receipt = dict(schema='annotator2-bundle-v89', selection_sha256=sha(SEL), seed=sel['seed'], groups={})
    for g, frames in sel['frames'].items():
        src, dst = SRC/g, DIST/'packets'/g
        (dst/'frames').mkdir(parents=True)
        man = json.loads((src/'manifest.json').read_text(encoding='utf-8'))
        man['images'] = [im for im in man['images'] if im['source_frame_index'] in set(frames)]
        if len(man['images']) != len(frames): raise ValueError(f'{g}: selected frame missing from packet')
        man['annotator2_subset_v89'] = dict(frames=frames, parent_manifest_sha256=sha(src/'manifest.json'))
        for k in ('video_path',): man.pop(k, None)
        (dst/'manifest.json').write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding='utf-8')
        for im in man['images']:
            name = f"{im['source_frame_index']:05d}.png"; shutil.copy2(src/'frames'/name, dst/'frames'/name)
        blank = blank_review(man)
        for slot in ('1', '2'):   # ReviewStore expects both templates; both are blank (no annotator-1 data)
            (dst/f'reviewer_{slot}.json').write_text(json.dumps(blank, ensure_ascii=False), encoding='utf-8')
        info = json.loads((src/'packet_v79.json').read_text(encoding='utf-8')); video = info.get('video_path')
        row = dict(frames=frames, clip=None)
        if video and Path(video).exists():
            off = clip(video, [im['decoded_pts_s'] for im in man['images']], dst/'clip.webm')
            (dst/'clip.json').write_text(json.dumps(dict(offset_s=off, source_sha256=man['source_sha256'])), encoding='utf-8')
            row['clip'] = dict(offset_s=off, bytes=(dst/'clip.webm').stat().st_size)
        receipt['groups'][g] = row
    (DIST/'packets'/'order.json').write_text(json.dumps(dict(groups=list(sel['frames']))), encoding='utf-8')
    (DIST/'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=1), encoding='utf-8')
    (DIST/'2차검토_시작.bat').write_text(BAT.replace('\n', '\r\n'), encoding='utf-8')
    (DIST/'읽어주세요.txt').write_text(README, encoding='utf-8')
    guide = ROOT/'docs/annotator2_guide_v89.md'
    if guide.exists(): shutil.copy2(guide, DIST/'안내서_v89.md')
    if with_python:
        base = Path(sys.base_prefix)
        def ignore(d, names): return [n for n in names if n in PY_SKIP or (Path(d) == base and n in ('Scripts', 'Doc', 'tcl', 'Tools', 'include', 'libs'))]
        shutil.copytree(base, DIST/'python', ignore=ignore)
    if make_zip:
        z = shutil.make_archive(str(DIST), 'zip', root_dir=DIST.parent, base_dir=DIST.name)
        print('zip', z, round(Path(z).stat().st_size / 1e6, 1), 'MB')
    print('bundle', DIST, sum(len(v) for v in sel['frames'].values()), 'frames', len(sel['frames']), 'groups')


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--with-python', action='store_true'); a.add_argument('--zip', action='store_true')
    x = a.parse_args(); build(x.with_python, x.zip)
