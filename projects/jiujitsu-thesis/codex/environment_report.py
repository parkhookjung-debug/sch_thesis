"""Verify saved predictions and create a portable, no-server comparison viewer."""
import argparse
import copy
import html
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from environment_pose_probe import diagnostics, read_image, render


def relocated(path, mappings):
    path = Path(path)
    for item in mappings:
        try:
            return Path(item['to'])/path.relative_to(Path(item['from']))
        except ValueError:
            pass
    return path


def compact_panel(image, people, threshold, title):
    panel = render(image, people, threshold, title)
    tile = Image.fromarray(image)
    tile.thumbnail((590, 650))
    top = 42+(650-tile.height)//2
    result = Image.new('RGB', (600, 38+tile.height), 'white')
    result.paste(panel.crop((0, 0, 600, 32)), (0, 0))
    result.paste(panel.crop((0, top, 600, top+tile.height)), (0, 38))
    return result


def run(args):
    sys.path.insert(0, str(args.root/'tools/two_athlete'))
    from recovery_probe import read, digest, atomic_json
    plan, review = read(args.plan), read(args.review)
    mappings = read(args.relocation)['mappings'] if args.relocation else []
    states = {m: read(args.results/m/'checkpoint.json') for m in ('rtmo', 'paf')}
    verified = 0
    for mode, state in states.items():
        if state['status'] != 'complete' or state['provenance']['plan_sha256'] != digest(args.plan):
            raise ValueError('Prediction plan differs')
        if sorted(state['completed']) != list(range(len(plan['tasks']))):
            raise ValueError('Incomplete predictions')
        for name, sha in state['files'].items():
            if Path(name).name != name or digest(args.results/mode/name) != sha:
                raise ValueError('Prediction artifact changed')
            verified += 1
    for source in plan['videos']:
        if digest(relocated(source['source_path'], mappings)) != source['source_sha256']:
            raise ValueError('Media source changed')
        if digest(relocated(source['receipt_path'], mappings)) != source['receipt_sha256']:
            raise ValueError('Receipt changed')
    notes = {r['video_id']: r for r in review['videos']}
    if set(notes) != {t['video_id'] for t in plan['tasks']} or review['not_ground_truth'] is not True:
        raise ValueError('Review scope differs')
    figures, cases = {}, []
    for task in plan['tasks']:
        path = relocated(task['image'], mappings)
        if digest(path) != task['image_sha256']:
            raise ValueError('Raw frame changed')
        image = read_image(path)
        panels = [compact_panel(image, [], 0., f'RAW | {task["video_id"]} | {task["pts_s"]:.3f}s')]
        statistics = {}
        for mode in ('rtmo', 'paf'):
            record = read(args.results/mode/f'case_{task["index"]:03d}.json')
            if record['task'] != task:
                raise ValueError('Task mismatch')
            threshold = states[mode]['provenance']['settings']['joint_preview_threshold']
            stats = diagnostics(record['candidates'], task['width'], task['height'], threshold)
            if stats != record['diagnostics']:
                raise ValueError('Diagnostic recomputation differs')
            arrays = np.load(args.results/mode/f'case_{task["index"]:03d}.npz', allow_pickle=False)
            for name in arrays.files:
                if not np.isfinite(arrays[name]).all():
                    raise ValueError('Nonfinite raw outputs')
            if mode == 'rtmo' and arrays['actual_bgr'].shape != (640, 640, 3):
                raise ValueError('Wrong RTMO actual input shape')
            if mode == 'paf' and arrays['actual_tensor'].shape[:2] != (1, 3):
                raise ValueError('Wrong PAF actual input shape')
            arrays.close()
            statistics[mode] = stats
            panels.append(compact_panel(image, record['candidates'], threshold,
                f'{mode.upper()} | {len(record["candidates"])} candidates (not athlete count)'))
        figure = Image.new('RGB', (1800, panels[0].height), 'white')
        for i, panel in enumerate(panels):
            figure.paste(panel, (i*600, 0))
        name = f'comparison_{task["index"]:03d}.jpg'
        figure.save(args.output/name, quality=95)
        figures[name] = digest(args.output/name)
        cases.append(dict(index=task['index'], video_id=task['video_id'], frame=task['frame'],
            pts_s=task['pts_s'], cohort=task['cohort'], image=name, statistics=statistics,
            environment=notes[task['video_id']]['environment'], observation=notes[task['video_id']]['observation']))
    portable = copy.deepcopy(plan)
    for task in portable['tasks']:
        task['image'] = str(relocated(task['image'], mappings))
    for source in portable['videos']:
        for key in ('source_path', 'receipt_path'):
            source[key] = str(relocated(source[key], mappings))
    portable['historical_plan_sha256'] = digest(args.plan)
    portable['note'] += ' Path relocation only; historical inference checkpoints use the original plan hash.'
    atomic_json(args.output/'portable_plan.json', portable)
    payload = json.dumps(cases, ensure_ascii=True).replace('<', '\\u003c')
    page = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BJJ 환경별 비교</title><style>
*{box-sizing:border-box;letter-spacing:0}body{margin:0;background:#f4f6f7;color:#182024;font-family:Arial,'Malgun Gothic',sans-serif}
header{padding:18px 24px;background:white;border-bottom:1px solid #ccd3d6}h1{font-size:21px;margin:0 0 8px}p{font-size:14px;line-height:1.5;margin:6px 0}
nav{display:flex;gap:12px;flex-wrap:wrap;margin-top:14px}label{display:grid;gap:4px;font-size:13px}select{font:inherit;padding:8px;max-width:100%;border:1px solid #9aa9b0;border-radius:4px;background:white}
main{padding:16px 24px}figure{margin:0;width:100%;height:68vh;background:white;display:flex;align-items:center;justify-content:center}img{max-width:100%;max-height:100%;object-fit:contain}aside{padding:12px 0;max-width:1100px}.warning{color:#8c3b18}a{color:#006e70}@media(max-width:600px){header,main{padding:12px}nav,label{width:100%}figure{height:48vh}}
</style><header><h1>주짓수 환경별 포즈 비교</h1><p>9개 영상 · 27장면 · RTMO / PAF · 전체 화면 자동 검출</p>
<p class="warning">개발용 진단 · 정답 및 선수 ID 미검증 · D 번호는 프레임별 검출 후보</p>
<nav><label>영상<select id="video"></select></label><label>장면<select id="frame"></select></label></nav></header>
<main><figure><img id="comparison" alt="원본, RTMO, PAF 비교"></figure><aside><p id="environment"></p><p id="observation"></p><a id="full" target="_blank" rel="noopener">비교 이미지</a></aside></main>
<script type="application/json" id="data">DATA</script><script>
const data=JSON.parse(document.getElementById('data').textContent),video=document.getElementById('video'),frame=document.getElementById('frame');
for(const id of [...new Set(data.map(x=>x.video_id))]){const o=document.createElement('option');o.value=id;o.textContent=(data.find(x=>x.video_id===id).cohort==='new'?'신규 · ':'기존 · ')+id;video.append(o)}
function show(){const row=data.find(x=>x.index===Number(frame.value));document.getElementById('comparison').src=row.image;document.getElementById('environment').textContent=row.environment;document.getElementById('observation').textContent=row.observation;document.getElementById('full').href=row.image}
function changeVideo(){frame.replaceChildren();for(const row of data.filter(x=>x.video_id===video.value)){const o=document.createElement('option');o.value=row.index;o.textContent=row.pts_s.toFixed(3)+' s · frame '+row.frame;frame.append(o)}show()}
video.value='w-W0ug7Edag';video.addEventListener('change',changeVideo);frame.addEventListener('change',show);changeVideo();
</script></html>'''.replace('DATA', payload)
    (args.output/'index.html').write_text(page, encoding='utf-8')
    for name in ('index.html', 'portable_plan.json'):
        figures[name] = digest(args.output/name)
    atomic_json(args.output/'audit.json', dict(historical_plan_sha256=digest(args.plan),
        review_sha256=digest(args.review), prediction_checkpoints={m:digest(args.results/m/'checkpoint.json') for m in states},
        artifact_hashes_verified=verified, source_videos_verified=len(plan['videos']),
        diagnostic_records_recomputed=len(cases)*2, files=figures, cases=cases,
        inference_performed=False, accuracy=None, relocation=mappings))
    print(f'Verified {verified} prediction artifacts, {len(cases)*2} diagnostics; generated 27 comparisons.', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'plan', 'results', 'review', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--relocation', type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)
