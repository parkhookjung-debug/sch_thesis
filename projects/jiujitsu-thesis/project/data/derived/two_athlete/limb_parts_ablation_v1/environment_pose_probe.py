"""Frozen full-frame RTMO/PAF comparison across development environments."""
import argparse
from collections import defaultdict
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

COCO_EDGES = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
              (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
SAMPLE_SLOTS = (0, 2, 5)
RTMO_SHA = '090096ca90f29163cc4f67137dcc0cd4b2ee95ea0af11764fbfda88dd2ae1140'


def read_image(path):
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError('Image decode failed: ' + str(path))
    return im


def availability(xy, scores, width, height, threshold):
    xy, scores = np.asarray(xy, float), np.asarray(scores, float)
    if xy.shape != (17, 2) or scores.shape != (17,) or not np.isfinite([width, height, threshold]).all():
        raise ValueError('Expected COCO17 arrays')
    return (np.isfinite(xy).all(axis=1) & np.isfinite(scores) & (scores >= threshold)
            & (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height))


def diagnostics(candidates, width, height, threshold):
    valid = [availability(c['xy'], c['scores'], width, height, threshold) for c in candidates]
    return dict(all_person_candidates=len(candidates),
        all_person_lower_available=sum(int(v[11:17].sum()) for v in valid),
        all_person_complete_leg_chains=sum(int(v[list(chain)].all()) for v in valid
                                          for chain in ((11, 13, 15), (12, 14, 16))),
        accuracy=None, athlete_detection_rate=None, identity_verified=False)


def render(image, candidates, threshold, label):
    canvas = image.copy()
    h, w = canvas.shape[:2]
    colors = [(0, 210, 255), (245, 80, 220), (0, 240, 80), (255, 160, 0)]
    for i, person in enumerate(candidates):
        xy = np.asarray(person['xy'])
        valid = availability(xy, person['scores'], w, h, threshold)
        color = colors[i % len(colors)]
        for a, b in COCO_EDGES:
            if valid[a] and valid[b]:
                cv2.line(canvas, tuple(np.rint(xy[a]).astype(int)), tuple(np.rint(xy[b]).astype(int)), color, 2)
        for j in np.flatnonzero(valid):
            p = tuple(np.rint(xy[j]).astype(int))
            cv2.circle(canvas, p, 4, color, -1)
            if j >= 11:
                cv2.putText(canvas, str(j), p, cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1)
        if valid.any():
            p = tuple(np.rint(xy[np.flatnonzero(valid)[0]]).astype(int))
            cv2.putText(canvas, f'D{i}', p, cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
    tile = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    tile.thumbnail((590, 650))
    panel = Image.new('RGB', (600, 700), 'white')
    panel.paste(tile, ((600-tile.width)//2, 42+(650-tile.height)//2))
    ImageDraw.Draw(panel).text((8, 8), label, fill='black')
    return panel


def prepare_plan(args, read, digest, atomic_json):
    from video_batch_prepare import IDS, verify_receipt
    from environment_video_prepare import validate_manifest
    sources = validate_manifest(read(args.sources))
    videos = [(vid, args.root/'data/derived/video_batch_v1'/vid, 'existing') for vid in IDS]
    videos += [(r['video_id'], args.batch/r['video_id'], 'new') for r in sources]
    tasks, source_rows = [], []
    for vid, folder, cohort in videos:
        receipt = read(folder/'receipt.json')
        if receipt['status'] != 'prepared' or receipt['video_id'] != vid or len(receipt['samples']) != 6:
            raise ValueError('Unprepared source')
        verify_receipt(folder, receipt)
        source_rows.append(dict(video_id=vid, cohort=cohort, receipt_path=str((folder/'receipt.json').resolve()),
            receipt_sha256=digest(folder/'receipt.json'), source_sha256=receipt['source_sha256'],
            source_path=receipt['source_path'], width=receipt['width'], height=receipt['height']))
        for slot in SAMPLE_SLOTS:
            sample = receipt['samples'][slot]
            tasks.append(dict(index=len(tasks), video_id=vid, cohort=cohort, sample_slot=slot,
                frame=sample['source_frame_index'], pts_s=sample['pts_s'], width=sample['width'], height=sample['height'],
                image=str((folder/sample['file']).resolve()), image_sha256=sample['sha256']))
    if len({(t['video_id'], t['frame']) for t in tasks}) != len(tasks):
        raise ValueError('Duplicate tasks')
    plan = dict(tasks=tasks, videos=source_rows, sample_slots=list(SAMPLE_SLOTS),
        new_sources_sha256=digest(args.sources), split='development_only', manual_boxes=False,
        manual_joint_prompts=False, automatic_tracking=False, selection='fixed before model output',
        accuracy=None, training_eligible=False,
        note='One camera per frame; no view fusion. Broadcast cuts/replays not temporal tracks.')
    if args.plan.exists():
        if read(args.plan) != plan:
            raise ValueError('Plan already exists and differs')
    else:
        atomic_json(args.plan, plan)
    print(f'Frozen {len(tasks)} frames from {len(videos)} videos.', flush=True)


def verify_vendor(vendor, expected):
    def git(*params):
        return subprocess.check_output(['git', '-c', 'safe.directory='+vendor.as_posix(),
                                        '-C', str(vendor), *params], text=True).strip()
    if git('rev-parse', 'HEAD') != expected or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Vendor differs')


def run_model(args, read, digest, atomic_json):
    plan = read(args.plan)
    if plan['manual_boxes'] or plan['split'] != 'development_only' or plan['automatic_tracking']:
        raise ValueError('Unexpected plan contract')
    for t in plan['tasks']:
        if digest(Path(t['image'])) != t['image_sha256']:
            raise ValueError('Raw frame changed')
    common = args.root/'data/derived/two_athlete'
    from rtmo_probe import decode, VENDOR_COMMIT
    from torso_paf_probe import COMMIT, MODEL_SHA, COCO_TO_OPEN, to_image, chain_audit, EDGES, PAF_IDS
    if args.mode == 'rtmo':
        vendor = common/'vendor/rtmlib'
        model_path = common/'models/rtmo_l_body7_640/end2end.onnx'
        expected, commit = RTMO_SHA, VENDOR_COMMIT
        settings = dict(input_wh=[640, 640], det_score=.3, nms_iou=.65, joint_preview_threshold=.3)
        package_names = ('numpy', 'onnxruntime', 'opencv-python', 'Pillow')
    else:
        vendor = common/'vendor/lightweight-openpose'
        model_path = common/'models/lightweight_openpose_370000.pth'
        expected, commit = MODEL_SHA, COMMIT
        settings = dict(height=368, stride=8, upsample=4, cpu_threads=4, joint_preview_threshold=0.)
        package_names = ('numpy', 'torch', 'opencv-python', 'Pillow')
    if digest(model_path) != expected:
        raise ValueError('Model changed')
    verify_vendor(vendor, commit)
    code = {'environment_pose_probe.py': Path(__file__),
            **{name: args.root/'tools/two_athlete'/name for name in
               ('recovery_probe.py', 'rtmo_probe.py', 'torso_paf_probe.py')}}
    provenance = dict(plan_sha256=digest(args.plan), mode=args.mode, model_sha256=expected,
        vendor_commit=commit, settings=settings, code_hashes={n: digest(p) for n, p in code.items()},
        vendor_python_hashes={p.relative_to(vendor).as_posix(): digest(p) for p in vendor.rglob('*.py')},
        packages={n: importlib.metadata.version(n) for n in package_names})
    cp = args.output/'checkpoint.json'
    if cp.exists():
        state = read(cp)
        if state['provenance'] != provenance:
            raise ValueError('Changed run contract')
        for name, sha in state['files'].items():
            if Path(name).name != name or digest(args.output/name) != sha:
                raise ValueError('Artifact changed: ' + name)
        if len(set(state['completed'])) != len(state['completed']) or not set(state['completed']) <= set(range(len(plan['tasks']))):
            raise ValueError('Invalid completion indices')
        if state['status'] == 'complete':
            if len(state['completed']) != len(plan['tasks']):
                raise ValueError('Premature completion')
            print('Complete artifacts verified; no inference.', flush=True)
            return
    else:
        if any(p.name != '.running.lock' for p in args.output.iterdir()):
            raise ValueError('Nonempty output')
        state = dict(provenance=provenance, completed=[], files={}, status='in_progress')
        for name, path in {**code, 'plan_snapshot.json': args.plan}.items():
            shutil.copyfile(path, args.output/name)
            state['files'][name] = digest(args.output/name)
        atomic_json(cp, state)
    sys.path.insert(0, str(vendor))
    if args.mode == 'rtmo':
        from rtmlib import RTMO
        from rtmlib.tools.object_detection.post_processings import multiclass_nms
        model = RTMO(str(model_path), model_input_size=(640, 640), backend='onnxruntime', device='cpu')
    else:
        import torch
        from models.with_mobilenet import PoseEstimationWithMobileNet
        from modules.keypoints import extract_keypoints, group_keypoints, BODY_PARTS_KPT_IDS, BODY_PARTS_PAF_IDS
        from demo import infer_fast
        if tuple(map(tuple, BODY_PARTS_KPT_IDS)) != EDGES or tuple(map(tuple, BODY_PARTS_PAF_IDS)) != PAF_IDS:
            raise ValueError('Skeleton schema mismatch')
        torch.set_num_threads(4)
        model = PoseEstimationWithMobileNet().eval()
        weights = torch.load(model_path, map_location='cpu', weights_only=True)['state_dict']
        target = model.state_dict()
        if any(k not in weights or weights[k].shape != v.shape for k, v in target.items()):
            raise ValueError('Missing trained tensors')
        if any(not k.startswith(('refinement_stages.1.', 'refinement_stages.2.')) for k in weights if k not in target):
            raise ValueError('Unexpected extra tensors')
        model.load_state_dict({k: weights[k] for k in target}, strict=True)
    for i in [i for i in range(len(plan['tasks'])) if i not in state['completed']][:args.max_cases]:
        task = plan['tasks'][i]
        image = read_image(task['image'])
        if image.shape != (task['height'], task['width'], 3):
            raise ValueError('Image shape mismatch')
        start = time.perf_counter()
        if args.mode == 'rtmo':
            actual, ratio = model.preprocess(image)
            raw = model.inference(actual)
            decoded = decode(raw, ratio, [0, 0], multiclass_nms)
            candidates = [dict(xy=c['raw_xy'], scores=c['raw_keypoint_scores'],
                               box=c['box_xyxy'], detector_score=c['detection_score']) for c in decoded]
            arrays = dict(dets=raw[0], poses=raw[1], actual_bgr=actual, ratio=ratio)
        else:
            captured = []
            hook = model.register_forward_pre_hook(lambda m, inp: captured.append(inp[0].detach().cpu().numpy().copy()))
            try:
                with torch.inference_mode():
                    heatmaps, pafs, scale, pad = infer_fast(model, image, 368, 8, 4, True)
            finally:
                hook.remove()
            if len(captured) != 1 or not np.isfinite(heatmaps).all() or not np.isfinite(pafs).all():
                raise ValueError('Invalid model input/output')
            typed, count = [], 0
            for j in range(18):
                count += extract_keypoints(heatmaps[:, :, j].copy(), typed, count)
            entries, keypoints = group_keypoints(typed, pafs)
            candidates = []
            for entry in entries:
                points = [None if k < 0 else keypoints[int(k), :2].tolist() for k in entry[:18]]
                xy, scores = [], []
                for j in range(17):
                    k = int(entry[COCO_TO_OPEN[j]])
                    xy.append([-1., -1.] if k < 0 else to_image(keypoints[k, :2], scale, pad, [0, 0]).tolist())
                    scores.append(-1. if k < 0 else float(keypoints[k, 2]))
                candidates.append(dict(xy=xy, scores=scores, grouped_score=float(entry[-2]),
                                       connection_audit=chain_audit(points, pafs)))
            arrays = dict(heatmaps=heatmaps, pafs=pafs, actual_tensor=captured[0], entries=entries,
                          keypoints=keypoints, scale=scale, pad=pad)
        elapsed = time.perf_counter()-start
        threshold = settings['joint_preview_threshold']
        row = dict(task=task, mode=args.mode, candidates=candidates,
            diagnostics=diagnostics(candidates, task['width'], task['height'], threshold),
            elapsed_seconds=elapsed, timing_scope='preprocess, forward, decode; excludes load and save',
            accuracy=None, automatic_tracking=False, verified_identity=False, training_steps=0)
        stem = f'case_{i:03d}'
        np.savez_compressed(args.output/(stem+'.npz'), **arrays)
        render(image, candidates, threshold, f'{args.mode} | {task["video_id"]} | f{task["frame"]}').save(args.output/(stem+'.jpg'), quality=95)
        atomic_json(args.output/(stem+'.json'), row)
        for suffix in ('.npz', '.jpg', '.json'):
            name = stem+suffix
            state['files'][name] = digest(args.output/name)
        state['completed'].append(i)
        atomic_json(cp, state)
        print(f'{args.mode} {i+1}/{len(plan["tasks"])}: {len(candidates)} all-person candidates', flush=True)
    if len(state['completed']) == len(plan['tasks']):
        state['status'] = 'complete'
    atomic_json(cp, state)
    print(state['status'], len(state['completed']), flush=True)


def compare(args, read, digest, atomic_json):
    plan = read(args.plan)
    states = {m: read(args.results/m/'checkpoint.json') for m in ('rtmo', 'paf')}
    for m, state in states.items():
        if state['status'] != 'complete' or state['provenance']['plan_sha256'] != digest(args.plan):
            raise ValueError('Incomplete or mismatched comparison')
        for name, sha in state['files'].items():
            if digest(args.results/m/name) != sha:
                raise ValueError('Result changed')
    grouped = defaultdict(list)
    for task in plan['tasks']:
        grouped[task['video_id']].append(task)
    summary = []
    artifacts = {}
    for vid, tasks in grouped.items():
        sheet = Image.new('RGB', (1800, 60+700*len(tasks)), 'white')
        ImageDraw.Draw(sheet).text((10, 10), f'{vid} | SAME RAW FRAMES | automatic full frame | D labels NOT athlete IDs', fill='black')
        for row_i, task in enumerate(tasks):
            raw = render(read_image(task['image']), [], 0., f'RAW | frame {task["frame"]} | PTS {task["pts_s"]:.3f}s')
            sheet.paste(raw, (0, 60+700*row_i))
            item = dict(video_id=vid, cohort=task['cohort'], frame=task['frame'], conditions={})
            for col, mode in enumerate(('rtmo', 'paf'), 1):
                stem = f'case_{task["index"]:03d}'
                sheet.paste(Image.open(args.results/mode/(stem+'.jpg')), (600*col, 60+700*row_i))
                record = read(args.results/mode/(stem+'.json'))
                if record['task'] != task:
                    raise ValueError('Comparison task mismatch')
                item['conditions'][mode] = record['diagnostics']
            summary.append(item)
        name = 'compare_'+vid+'.jpg'
        sheet.save(args.output/name, quality=95)
        artifacts[name] = digest(args.output/name)
    atomic_json(args.output/'audit.json', dict(plan_sha256=digest(args.plan),
        result_checkpoints={m: digest(args.results/m/'checkpoint.json') for m in states},
        comparisons=summary, files=artifacts, frames=len(summary), models=2,
        accuracy=None, identity_accuracy=None, independent_validation=False, training_steps=0))
    print(f'Compared {len(summary)} frames, {len(grouped)} videos, two frozen models.', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--mode', choices=['plan', 'rtmo', 'paf', 'compare'], required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--sources', type=Path)
    p.add_argument('--batch', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--results', type=Path)
    p.add_argument('--max-cases', type=int, default=9)
    args = p.parse_args()
    if not 1 <= args.max_cases <= 100:
        p.error('max-cases must be 1..100')
    args.root = args.root.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.root/'tools/two_athlete'))
    from recovery_probe import read, digest, atomic_json
    lock = args.output/'.running.lock'
    with lock.open('x') as stream:
        stream.write(str(os.getpid()))
    try:
        if args.mode == 'plan':
            prepare_plan(args, read, digest, atomic_json)
        elif args.mode == 'compare':
            compare(args, read, digest, atomic_json)
        else:
            run_model(args, read, digest, atomic_json)
    finally:
        lock.unlink()
