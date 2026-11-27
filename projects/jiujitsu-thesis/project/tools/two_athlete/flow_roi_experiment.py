"""Bounded, resumable past-flow crop versus detector crop RTMW experiment."""
import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from flow_roi_pose import (ARMS, SETTINGS, MODEL_SHA, VENDOR_COMMIT, EDGES, LOWER,
                           CropMemory, pose_arrays, validate_prediction, frame_diagnostics)
from recovery_probe import read, digest, atomic_json

CODE = ('flow_roi_pose.py', 'flow_roi_experiment.py', 'recovery_probe.py')


def verify_files(folder, files):
    for name, sha in files.items():
        if digest(folder / name) != sha:
            raise ValueError('Changed output: ' + name)


def build_packet(root, review_path, limit=None):
    from causal_leg_experiment import check_sources
    from causal_leg_memory import PairSelector
    from upper_hypothesis_groups import group_candidates
    from upper_sequence_tracker import UpperTracker
    from raft_flow_prior import DenseFlowPrior
    plan, source_contract = check_sources(root, review_path)
    review = read(review_path)
    base = root / 'data/derived/two_athlete'
    tasks, inputs = [], {}
    for path in (base/'upper_sequence_frames_v1/sequence_plan.json', review_path,
                 base/'upper_sequence_rtmo_v1/checkpoint.json', base/'upper_sequence_analysis_v1/checkpoint.json',
                 base/'raft_flow_v1/checkpoint.json'):
        inputs[str(path)] = digest(path)
    for clip in plan['clips']:
        tracker, selector = UpperTracker(), PairSelector()
        memory = CropMemory(DenseFlowPrior(clip, base/'raft_flow_v1'))
        baseline = read(base/'upper_sequence_analysis_v1'/(clip['name']+'.json'))['records']
        observations = clip['observations'] if limit is None else clip['observations'][:limit]
        for i, obs in enumerate(observations):
            t = obs['task']
            path = Path(obs['result']) if obs['reused'] else base/'upper_sequence_rtmo_v1'/f'case_{obs["result_index"]:03d}.json'
            raw = read(path)
            if any(raw['task'][k] != t[k] for k in ('video_id', 'frame', 'pts_s', 'width', 'height')):
                raise ValueError('Current source mismatch')
            image_path = Path(t['image'])
            if digest(image_path) != t['image_sha256'] or obs['reused'] and digest(path) != obs['result_sha256']:
                raise ValueError('Changed source frame/pose')
            inputs[str(path)], inputs[str(image_path)] = digest(path), t['image_sha256']
            image = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (360, 640, 3):
                raise ValueError('Expected fixed RGB frame dimensions')
            groups = group_candidates(raw['candidates'], 640, 360)['groups']
            shot = sum(t['frame'] >= cut for cut in review['clips'][clip['name']]['cut_before_frames'])
            upper = tracker.step(groups, 640, 360, t['pts_s'], shot)
            if upper != baseline[i]['conditions']['grouped']:
                raise ValueError('Changed upper baseline')
            pair = selector.step(groups, upper, 640, 360, shot)
            slots = memory.step(raw['candidates'], groups, upper, pair,
                                cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), t['pts_s'], shot)
            tasks.append(dict(index=len(tasks), clip=clip['name'], frame=t['frame'], pts_s=t['pts_s'],
                shot=shot, image=t['image'], image_sha256=t['image_sha256'], width=640, height=360,
                source_sha256=digest(path), pair_ids=pair, slots=slots,
                identity_verified=False, measurement_eligible=False, risk_warning=None))
    return dict(tasks=tasks, source_contract=source_contract, inputs=inputs,
        settings=SETTINGS, model_sha256=MODEL_SHA,
        code={n:digest(Path(__file__).with_name(n)) for n in CODE},
        training_updates=0, new_human_labels=0, new_videos=0, independent_accuracy=None)


def prepare(args):
    path = args.output/'packet.json'
    packet = build_packet(args.root, args.review)
    if path.exists():
        if read(path) != packet:
            raise ValueError('Changed packet; use new output')
    else:
        if any(p.name != '.running.lock' for p in args.output.iterdir()):
            raise ValueError('Use fresh packet output')
        atomic_json(path, packet)
    print('Prepared', len(packet['tasks']), 'frames; no pose inference', flush=True)


def load_packet(path, root):
    packet = read(path)
    if packet['settings'] != SETTINGS or packet['model_sha256'] != MODEL_SHA:
        raise ValueError('Changed packet settings/model')
    for n, sha in packet['code'].items():
        if digest(Path(__file__).with_name(n)) != sha:
            raise ValueError('Changed packet code')
    for name, sha in packet['inputs'].items():
        if digest(Path(name)) != sha:
            raise ValueError('Changed packet input')
    for name, sha in packet['source_contract']['protected'].items():
        if digest(root/name) != sha:
            raise ValueError('Changed protected model/review')
    return packet


def runtime_contract(args, packet):
    import importlib.metadata
    if digest(args.model) != MODEL_SHA:
        raise ValueError('Changed model')
    git = lambda *parts: subprocess.check_output(['git', '-c', 'safe.directory='+str(args.vendor.resolve()),
                '-C', str(args.vendor), *parts], text=True).strip()
    if git('rev-parse', 'HEAD') != VENDOR_COMMIT or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Changed tracked vendor')
    vendor_hashes = {str(p.relative_to(args.vendor)):digest(p) for p in sorted((args.vendor/'rtmlib').rglob('*.py'))}
    return dict(packet_sha256=digest(args.packet), model_sha256=MODEL_SHA,
        pipeline_sha256=digest(args.model.with_name('pipeline.json')), vendor_commit=VENDOR_COMMIT,
        vendor_python_sha256=vendor_hashes, model_input_wh=[288, 384], affine_padding=1.25,
        color_order='RGB before vendor normalization', device='CPUExecutionProvider',
        packages={n:importlib.metadata.version(n) for n in ('numpy', 'opencv-python', 'Pillow', 'onnxruntime')},
        code=packet['code'], maximum_crops_per_arm_per_frame=2,
        identical_current_rgb_and_box_reused=True)


def make_model(args):
    sys.path.insert(0, str(args.vendor.resolve()))
    from rtmlib import RTMPose
    model = RTMPose(str(args.model), model_input_size=(288, 384), to_openpose=False,
                   backend='onnxruntime', device='cpu')
    if model.session.get_inputs()[0].shape[1:] != [3, 384, 288]:
        raise ValueError('Wrong model graph dimensions')
    return model


def infer_task(model, task):
    if len(task['slots']) > 2:
        raise ValueError('Two-crop arm budget exceeded')
    if digest(Path(task['image'])) != task['image_sha256']:
        raise ValueError('Changed current RGB')
    image = cv2.imdecode(np.fromfile(task['image'], np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (360, 640, 3):
        raise ValueError('Unexpected current image')
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    outputs, cache, timings = [], {}, []
    for slot in task['slots']:
        row = dict(track_id=slot['track_id'])
        for arm in ARMS:
            box = slot[arm]
            key = tuple(box)
            if key not in cache:
                start = time.perf_counter()
                xy, scores = model(rgb, bboxes=[box])
                seconds = time.perf_counter() - start
                cache[key] = dict(prediction=validate_prediction(xy, scores), inference_index=len(timings))
                timings.append(seconds)
            row[arm] = dict(cache[key]['prediction'], input_box=box,
                            inference_index=cache[key]['inference_index'])
        outputs.append(row)
    return dict(task=task, outputs=outputs, pose_forwards=len(timings),
        inference_seconds=timings, requested_crops_per_arm=len(task['slots']),
        diagnostics=frame_diagnostics(task, outputs), training_updates=0,
        identity_verified=False, measurement_eligible=False, risk_warning=None)


def render(row):
    task = row['task']
    image = cv2.imdecode(np.fromfile(task['image'], np.uint8), cv2.IMREAD_COLOR)
    panel = Image.new('RGB', (1920, 424), 'white'); draw = ImageDraw.Draw(panel)
    for col, arm in enumerate(('rtmo_context',) + ARMS):
        canvas = image.copy()
        for i, slot in enumerate(task['slots']):
            color = ((0, 220, 240), (255, 70, 170))[task['pair_ids'].index(slot['track_id'])]
            pose = slot['current_rtmo'] if col == 0 else row['outputs'][i][arm]
            xy, _, valid = pose_arrays(pose, 640, 360, 17 if col == 0 else 133)
            box = slot['detector_box'] if col == 0 else slot[arm]
            cv2.rectangle(canvas, tuple(np.rint(box[:2]).astype(int)), tuple(np.rint(box[2:]).astype(int)), color, 1)
            for a, b in EDGES:
                if valid[a] and valid[b]:
                    cv2.line(canvas, tuple(np.rint(xy[a]).astype(int)), tuple(np.rint(xy[b]).astype(int)), color, 2)
            for j in (range(5, 17) if col == 0 else range(5, 23)):
                if valid[j]:
                    cv2.circle(canvas, tuple(np.rint(xy[j]).astype(int)), 3, color, -1)
            cv2.putText(canvas, 'T'+str(slot['track_id']), (int(box[0]), max(16, int(box[1]))), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
        panel.paste(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)), (640*col, 40))
        draw.text((640*col+5, 3), f'{arm} | {task["clip"]} f{task["frame"]}', fill='black')
        draw.text((640*col+5, 19), 'Unverified provisional IDs; raw current model poses', fill='black')
        draw.text((640*col+5, 403), 'RTMO context != model ablation' if col == 0 else 'Same RTMW / RGB / budget; score>=0.3 display, NOT visibility', fill='black')
    return panel


def summarize(rows):
    clips = {}
    all_timings = []
    for row in rows:
        task = row['task']; c = clips.setdefault(task['clip'], dict(frames=0, eligible_slots=0,
            proposal_status={}, changed_boxes=0, pose_forwards=0, detector_box={}, flow_box={}))
        c['frames'] += 1; c['eligible_slots'] += len(task['slots']); c['pose_forwards'] += row['pose_forwards']
        status = Counter(c['proposal_status'])
        for slot in task['slots']:
            status[slot['proposal_status']] += 1
            c['changed_boxes'] += slot['flow_box'] != slot['detector_box']
        c['proposal_status'] = dict(status)
        all_timings.extend(row['inference_seconds'])
        for arm in ARMS:
            dest = c[arm]; d = row['diagnostics'][arm]
            for k in ('displayed_lower_points', 'displayed_shanks', 'same_label_near_pairs'):
                dest[k] = dest.get(k, 0) + d[k]
            dest.setdefault('raw_upper_anchor_errors', []).extend(d['raw_upper_anchor_errors'])
            dest.setdefault('raw_upper_own_preference', []).extend(d['raw_upper_own_preference'])
    for clip in clips.values():
        for arm in ARMS:
            d = clip[arm]
            errors = d.pop('raw_upper_anchor_errors'); preferences = d.pop('raw_upper_own_preference')
            d['upper_anchor_median_shoulder_scales'] = float(np.median(errors)) if errors else None
            d['upper_anchor_count'] = len(errors)
            d['upper_own_preference_count'] = sum(preferences); d['upper_preference_comparisons'] = len(preferences)
    return dict(clips=clips, pose_forwards=sum(r['pose_forwards'] for r in rows),
        requested_crops_each_arm=sum(len(r['task']['slots']) for r in rows),
        inference_seconds_sum=float(sum(all_timings)),
        inference_seconds_median=float(np.median(all_timings)) if all_timings else None,
        accuracy=None, IDSW=None, risk_validation=None, real_time_FPS=None,
        training_updates=0, new_videos=0, new_human_labels=0, automatic_deployment=False)


def finish(args, packet, cp):
    rows = [read(args.output/f'case_{i:03d}.json') for i in range(len(packet['tasks']))]
    for clip in dict.fromkeys(t['clip'] for t in packet['tasks']):
        subset = [r for r in rows if r['task']['clip'] == clip]
        panels = [render(r) for r in subset]
        panels[10].save(args.output/(clip+'_example.png'))
        panels[0].save(args.output/(clip+'.gif'), save_all=True, append_images=panels[1:], duration=100, loop=0)
        for page in range(3):
            sheet = Image.new('RGB', (1920, 2968), 'white')
            for i, panel in enumerate(panels[page*7:(page+1)*7]):
                sheet.paste(panel, (0, i*424))
            sheet.save(args.output/f'{clip}_{page}.jpg', quality=94)
        for n in [clip+'_example.png', clip+'.gif']+[f'{clip}_{i}.jpg' for i in range(3)]:
            cp['files'][n] = digest(args.output/n)
    atomic_json(args.output/'summary.json', summarize(rows)); cp['files']['summary.json'] = digest(args.output/'summary.json')
    cp['status'] = 'complete'; atomic_json(args.output/'checkpoint.json', cp)


def run(args):
    packet = load_packet(args.packet, args.root)
    contract = runtime_contract(args, packet)
    path = args.output/'checkpoint.json'
    if path.exists():
        cp = read(path)
        if cp['contract'] != contract:
            raise ValueError('Changed inference contract')
        if len(cp['completed']) != len(set(cp['completed'])) or not set(cp['completed']).issubset(range(len(packet['tasks']))):
            raise ValueError('Invalid completed indices')
        verify_files(args.output, cp['files'])
        if cp['status'] == 'complete':
            if set(cp['completed']) != set(range(len(packet['tasks']))):
                raise ValueError('Incomplete frame list')
            print('Complete crop comparison verified; model load/forward 0'); return
    else:
        if any(p.name != '.running.lock' for p in args.output.iterdir()):
            raise ValueError('Use fresh inference output')
        cp = dict(contract=contract, files={}, completed=[], status='in_progress')
        for n in CODE:
            shutil.copyfile(Path(__file__).with_name(n), args.output/n); cp['files'][n] = digest(args.output/n)
        atomic_json(path, cp)
    pending = [t for t in packet['tasks'] if t['index'] not in cp['completed']][:args.max_frames]
    model = make_model(args) if any(t['slots'] for t in pending) else None
    for t in pending:
        row = infer_task(model, t); name = f'case_{t["index"]:03d}.json'
        atomic_json(args.output/name, row); cp['files'][name] = digest(args.output/name); cp['completed'].append(t['index'])
        atomic_json(path, cp)
        print(t['clip'], t['frame'], 'slots', len(t['slots']), 'fresh forwards', row['pose_forwards'], flush=True)
    if len(cp['completed']) == len(packet['tasks']):
        finish(args, packet, cp); print(summarize([read(args.output/f'case_{i:03d}.json') for i in cp['completed']]), flush=True)
    else:
        print('Checkpoint', len(cp['completed']), '/', len(packet['tasks']), flush=True)


def audit(args):
    packet = load_packet(args.packet, args.root)
    rebuilt = build_packet(args.root, args.review)
    if rebuilt != packet:
        raise ValueError('Proposal replay mismatch')
    prefix = build_packet(args.root, args.review, 11)
    for clip in dict.fromkeys(t['clip'] for t in packet['tasks']):
        full = [dict(t, index=i) for i, t in enumerate(t for t in packet['tasks'] if t['clip'] == clip)][:11]
        short = [dict(t, index=i) for i, t in enumerate(t for t in prefix['tasks'] if t['clip'] == clip)]
        if full != short:
            raise ValueError('Future-dependent proposal')
    cp = read(args.comparison/'checkpoint.json'); verify_files(args.comparison, cp['files'])
    if cp['status'] != 'complete' or cp['contract']['packet_sha256'] != digest(args.packet) or cp['contract']['code'] != packet['code']:
        raise ValueError('Incomplete or changed comparison')
    if sorted(cp['completed']) != list(range(len(packet['tasks']))):
        raise ValueError('Incomplete/duplicate frame list')
    rows = []
    for t in packet['tasks']:
        r = read(args.comparison/f'case_{t["index"]:03d}.json')
        if r['task'] != t or len(r['outputs']) != len(t['slots']) or r['requested_crops_per_arm'] != len(t['slots']):
            raise ValueError('Wrong current inputs/budget')
        boxes = []
        for s, out in zip(t['slots'], r['outputs']):
            if out['track_id'] != s['track_id']:
                raise ValueError('Changed conditional ID')
            if s['past_pts'] is not None and not s['past_pts'] < t['pts_s']:
                raise ValueError('Noncausal prior')
            for arm in ARMS:
                pose = out[arm]; validate_prediction([pose['xy']], [pose['scores']])
                if pose['input_box'] != s[arm] or pose['identity_verified'] or pose['measurement_eligible'] or pose['risk_warning'] is not None or pose['joint_measurements'] is not None or pose['coordinate_source'] != 'fresh_current_rgb_rtmw':
                    raise ValueError('Changed output source/claims')
                key = tuple(s[arm])
                if key not in boxes:
                    boxes.append(key)
                if pose['inference_index'] != boxes.index(key):
                    raise ValueError('Bad inference reuse index')
        if r['pose_forwards'] != len(boxes) or len(r['inference_seconds']) != len(boxes) or r['diagnostics'] != frame_diagnostics(t, r['outputs']):
            raise ValueError('Changed inference count/diagnostics')
        reused = {}
        for out in r['outputs']:
            for arm in ARMS:
                p = out[arm]; key = p['inference_index']; value = (p['xy'], p['scores'])
                if key in reused and reused[key] != value:
                    raise ValueError('Identical input gave different cached outputs')
                reused[key] = value
        rows.append(r)
    if summarize(rows) != read(args.comparison/'summary.json'):
        raise ValueError('Summary replay mismatch')
    atomic_json(args.output/'audit.json', dict(frames=len(rows), prefix_frames=44,
        proposals_replayed=True, current_inference_metadata_checked=True, matching_crop_budget=True,
        cached_predictions_not_reinferred=True, protected_files=packet['source_contract']['protected'],
        comparison_sha256=digest(args.comparison/'checkpoint.json'), new_pose_forwards=0,
        independent_accuracy=None, summary=summarize(rows)))
    print('84 current inputs/results and 44 prefix proposals audited; new inference 0')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prepare', 'infer', 'audit'))
    p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--review', type=Path, default=Path('D:/Assign/JIUJITSU/configs/upper_sequence_review.json'))
    p.add_argument('--packet', type=Path); p.add_argument('--comparison', type=Path)
    p.add_argument('--model', type=Path, default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/models/rtmw_dw_x_l_384x288/end2end.onnx'))
    p.add_argument('--vendor', type=Path, default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/vendor/rtmlib'))
    p.add_argument('--output', type=Path, required=True); p.add_argument('--max-frames', type=int, default=8)
    args = p.parse_args()
    if not 1 <= args.max_frames <= 84 or args.stage != 'prepare' and args.packet is None or args.stage == 'audit' and args.comparison is None:
        p.error('Invalid stage inputs')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output/'.running.lock'; fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode('ascii')); os.close(fd)
        {'prepare':prepare, 'infer':run, 'audit':audit}[args.stage](args)
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
