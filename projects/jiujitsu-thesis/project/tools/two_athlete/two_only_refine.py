"""Two-visible-person, fixed-box PMPose/SAM prompt ablation; not accuracy GT."""
import argparse
import copy
import hashlib
import importlib.metadata
import os
from pathlib import Path
import site
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from recovery_probe import atomic_json, digest, read
from pmpose_probe import load_pmpose, extract_predictions, MODEL_HASH, FIELDS
from pose_mask_refine import sam_predictor, SAM_HASH, select_prompts, mask_diagnostics
from maskpose_probe import COMMIT, EDGES

CLIPS = {'gym_seated': 'w-W0ug7Edag', 'gym_inverted': '7k9gz9O2CWE'}
ARMS = ('no_mask', 'upper_mask', 'visibility_mask')
CODE = ('two_only_refine.py', 'recovery_probe.py', 'pmpose_probe.py',
        'pose_mask_refine.py', 'maskpose_probe.py', 'cross_video_pose_probe.py',
        'cross_video_mask_probe.py', 'topdown_pose_probe.py')
SETTINGS = dict(clips=CLIPS, frames_per_clip=21, input_wh=[640, 360],
    arms=list(ARMS), crop='identical current detector box in every arm',
    upper_joints=[0, 5, 6], minimum_upper_prompts=2, upper_score_threshold=.3,
    visibility_selection='top3 in-image PMPose predicted visibility; no threshold',
    sam_full_frame=True, sam_box_prompt=False, negative_prompts=False,
    mask_overlap_removal=False, refinement_iterations=1,
    independent_accuracy=None, training_updates=0, new_human_joint_labels=0,
    risk_warning=None, automatic_deployment=False)


def validate_tasks(tasks):
    if len(tasks) != 42:
        raise ValueError('Exactly 42 scoped observations required')
    for clip, video in CLIPS.items():
        rows = [t for t in tasks if t['clip'] == clip]
        if len(rows) != 21 or any(t['video_id'] != video for t in rows):
            raise ValueError('Unexpected clip/video scope')
        if any(b['frame']-a['frame'] != 3 or b['pts_s'] <= a['pts_s']
               for a, b in zip(rows, rows[1:])):
            raise ValueError('Changed sequence order')
    if any(t['clip'] not in CLIPS or t['shot'] != 0 or len(t['slots']) not in (0, 2)
           or t['width'] != 640 or t['height'] != 360 for t in tasks):
        raise ValueError('Unsupported frame/pair')
    for t in tasks:
        for s in t['slots']:
            box = np.asarray(s['detector_box'], float)
            if box.shape != (4,) or not np.isfinite(box).all() or (box[2:] <= box[:2]).any():
                raise ValueError('Invalid detector box')
            upper_prompts(s['current_rtmo'])


def upper_prompts(person):
    xy, scores = np.asarray(person['xy'], float), np.asarray(person['scores'], float)
    if xy.shape != (17, 2) or scores.shape != (17,) or not np.isfinite(xy).all() or not np.isfinite(scores).all():
        raise ValueError('Invalid current COCO17 observation')
    ids = [j for j in SETTINGS['upper_joints'] if scores[j] >= .3 and
           0 <= xy[j, 0] < 640 and 0 <= xy[j, 1] < 360]
    ids = list(dict((tuple(xy[j]), j) for j in ids).values())
    if len(ids) < 2:
        ids = []
    return dict(xy=xy[ids].tolist(), joint_indices=ids, owner_verified=False,
                policy='current RTMO nose/shoulders; scores are NOT visibility')


def image(task):
    p = Path(task['image'])
    if digest(p) != task['image_sha256']:
        raise ValueError('Changed scoped RGB')
    bgr = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (360, 640, 3):
        raise ValueError('Invalid scoped frame')
    return bgr


def prepare(root, output):
    base = root/'data/derived/two_athlete'
    source = base/'flow_roi_packet_v1/packet.json'
    upstream, plan = read(source), read(base/'upper_sequence_frames_v1/sequence_plan.json')
    tasks, inputs = [], {str(source): digest(source)}
    for clip in plan['clips']:
        if clip['name'] not in CLIPS:
            continue
        for obs in clip['observations']:
            t = obs['task']
            old = next(x for x in upstream['tasks'] if x['clip'] == clip['name'] and x['frame'] == t['frame'])
            p = Path(obs['result']) if obs['reused'] else base/'upper_sequence_rtmo_v1'/f'case_{obs["result_index"]:03d}.json'
            raw = read(p)
            if digest(p) != old['source_sha256'] or any(raw['task'][k] != t[k] for k in ('video_id', 'frame', 'pts_s', 'image_sha256')):
                raise ValueError('Changed selected RTMO source')
            for s in old['slots']:
                if s['current_rtmo'] != raw['candidates'][s['source_index']]:
                    raise ValueError('Current source association mismatch')
            tasks.append(dict(old, video_id=t['video_id'], source_path=str(p)))
            inputs[str(p)] = digest(p)
            inputs[t['image']] = t['image_sha256']
    validate_tasks(tasks)
    packet = dict(tasks=tasks, inputs=inputs, settings=SETTINGS,
                  protected=upstream['source_contract']['protected'],
                  scope_note='Only selected sampled segments, not entire source videos; developer screening not GT',
                  independent_accuracy=None, identity_verified=False)
    for t in tasks:
        image(t)
    for name, sha in packet['protected'].items():
        if digest(root/name) != sha:
            raise ValueError('Changed protected source')
    path = output/'packet.json'
    if path.exists() and read(path) != packet:
        raise ValueError('Changed packet; use fresh output')
    atomic_json(path, packet)
    for clip in CLIPS:
        rows = [t for t in tasks if t['clip'] == clip]
        for page in range(3):
            sheet = Image.new('RGB', (1280, 4*392), 'white')
            d = ImageDraw.Draw(sheet)
            for k, t in enumerate(rows[page*7:(page+1)*7]):
                x, y = (k % 2)*640, (k//2)*392
                d.text((x+8, y+8), f"{clip} f{t['frame']} | raw RGB | scope screening only", fill='black')
                sheet.paste(Image.fromarray(cv2.cvtColor(image(t), cv2.COLOR_BGR2RGB)), (x, y+30))
            sheet.save(output/f'raw_{clip}_{page}.jpg', quality=95)
    print('Prepared 42 observations; no competition inference; scope screening required', flush=True)


def load_packet(output, root):
    packet = read(output/'packet.json')
    if packet['settings'] != SETTINGS:
        raise ValueError('Changed packet settings')
    validate_tasks(packet['tasks'])
    for path, sha in packet['inputs'].items():
        if digest(Path(path)) != sha:
            raise ValueError('Changed packet source')
    for path, sha in packet['protected'].items():
        if digest(root/path) != sha:
            raise ValueError('Changed protected model/review')
    return packet


def checkpoint(folder, provenance):
    path = folder/'checkpoint.json'
    cp = read(path) if path.exists() else dict(provenance=provenance, completed=[], files={}, status='in_progress')
    if cp['provenance'] != provenance:
        raise ValueError('Changed runtime/input/code; use new output')
    for name, sha in cp['files'].items():
        if digest(folder/name) != sha:
            raise ValueError('Changed result')
    if cp['completed'] != list(range(len(cp['completed']))):
        raise ValueError('Non-prefix checkpoint')
    atomic_json(path, cp)
    return cp


def save_case(folder, cp, index, row, files):
    name = f'frame_{index:03d}.json'
    atomic_json(folder/name, row)
    for n in [name, *files]:
        cp['files'][n] = digest(folder/n)
    cp['completed'].append(index)
    cp['status'] = 'complete' if len(cp['completed']) == 42 else 'in_progress'
    atomic_json(folder/'checkpoint.json', cp)


def validate_dependency(folder):
    cp = read(folder/'checkpoint.json')
    if cp['status'] != 'complete' or cp['completed'] != list(range(42)):
        raise ValueError('Incomplete dependent stage')
    for n, sha in cp['files'].items():
        if digest(folder/n) != sha:
            raise ValueError('Changed dependent output')
    return digest(folder/'checkpoint.json')


def diagnostics(xy, fields, task):
    xy = np.asarray(xy)
    visible = np.asarray(fields['keypoints_visible'])
    presence = np.asarray(fields['keypoints_probs'])
    inside = (xy[..., 0] >= 0) & (xy[..., 0] < 640) & (xy[..., 1] >= 0) & (xy[..., 1] < 360)
    distance = []
    for row, s in enumerate(task['slots']):
        own = np.asarray(s['current_rtmo']['xy'])[[0, 5, 6]]
        rival = np.asarray(task['slots'][1-row]['current_rtmo']['xy'])[[0, 5, 6]]
        distance.append(dict(own_px=float(np.linalg.norm(xy[row, [0, 5, 6]]-own, axis=1).mean()),
                             rival_px=float(np.linalg.norm(xy[row, [0, 5, 6]]-rival, axis=1).mean())))
    lower = [13, 14, 15, 16]
    return dict(in_image_knee_ankle=int(inside[:, lower].sum()),
        model_visible_present_lower=int((inside[:, lower] & (visible[:, lower] >= .5) & (presence[:, lower] >= .5)).sum()),
        near_same_named_lower=int(((np.linalg.norm(xy[0, lower]-xy[1, lower], axis=1) < 6) & inside[0, lower] & inside[1, lower]).sum()),
        upper_distance=distance, independent_accuracy=None, identity_verified=False,
        measurement_eligible=False, risk_warning=None)


def run_stage(args):
    packet = load_packet(args.output, args.root)
    folder = args.output/args.stage
    base = args.root/'data/derived/two_athlete'
    vendor = base/'vendor/BBoxMaskPose'
    sha = SAM_HASH if args.stage == 'sam' else MODEL_HASH
    model_path = base/'models'/('SAM-pose2seg_hiera_b+.pt' if args.stage == 'sam' else 'PMPose-s-1.0.0.pth')
    git = lambda *p: subprocess.check_output(['git', '-c', 'safe.directory='+str(vendor.resolve()), '-C', str(vendor), *p], text=True).strip()
    if digest(model_path) != sha or git('rev-parse', 'HEAD') != COMMIT or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Changed vendor/model')
    dependencies = {}
    if args.stage in ('sam', 'masked'):
        dependencies['baseline'] = validate_dependency(args.output/'baseline')
    if args.stage == 'masked':
        dependencies['sam'] = validate_dependency(args.output/'sam')
    provenance = dict(stage=args.stage, packet=digest(args.output/'packet.json'), model=sha,
        vendor_commit=COMMIT, vendor_python={str(p.relative_to(vendor)):digest(p) for p in sorted(vendor.rglob('*.py'))},
        packages={n:importlib.metadata.version(n) for n in ('torch', 'numpy', 'opencv-python', 'Pillow')},
        code={n:digest(Path(__file__).with_name(n)) for n in CODE}, dependencies=dependencies)
    cp = checkpoint(folder, provenance)
    if cp['status'] == 'complete':
        print('Verified complete stage; zero model loads/forwards', flush=True)
        return
    import torch
    forward_calls = [0]
    if args.stage == 'sam':
        deps = base/'runtime/sam_pose2seg_v1'
        site.addsitedir(str(deps))
        sys.path.insert(0, str(deps))
        predictor = sam_predictor(vendor, model_path)
    else:
        sys.path.insert(0, str(vendor))
        from mmpose.apis import inference_topdown
        model = load_pmpose(vendor, model_path)
        pipeline = copy.deepcopy(model.cfg.test_dataloader.dataset.pipeline)
        captured = []
        hook = model.data_preprocessor.register_forward_hook(lambda m, i, o: captured.append(o['inputs'].detach().cpu().numpy().copy()))
        def count(m, i, o):
            forward_calls[0] += 1
        forward_hook = model.backbone.register_forward_hook(count)
    for index in range(len(cp['completed']), 42):
        task = packet['tasks'][index]
        bgr = image(task)
        row = dict(index=index, clip=task['clip'], frame=task['frame'], track_ids=[s['track_id'] for s in task['slots']],
                   boxes=[s['detector_box'] for s in task['slots']], identity_verified=False, independent_accuracy=None,
                   measurement_eligible=False, risk_warning=None, conditions={})
        files = []
        if not task['slots']:
            row['status'] = 'no_current_pair_withheld'
        elif args.stage == 'sam':
            before = read(args.output/'baseline'/f'frame_{index:03d}.json')['conditions']['no_mask']
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            with torch.inference_mode():
                t0 = time.perf_counter()
                predictor.set_image(rgb)
                row['image_encoder_seconds'] = time.perf_counter()-t0
                for arm in ARMS[1:]:
                    prompts = [upper_prompts(s['current_rtmo']) for s in task['slots']] if arm == 'upper_mask' else [
                        select_prompts(np.asarray(before['xy'][r]), np.asarray(before['fields']['keypoints_visible'][r]), 640, 360) for r in range(2)]
                    masks = np.zeros((2, 360, 640), np.uint8)
                    scores, seconds = [], []
                    for r, prompt in enumerate(prompts):
                        if not prompt['xy']:
                            scores.append(None)
                            seconds.append(0.)
                        else:
                            t0 = time.perf_counter()
                            m, score, _ = predictor.predict(point_coords=np.asarray(prompt['xy'], np.float32),
                                point_labels=np.ones(len(prompt['xy']), np.int32), box=None, multimask_output=False)
                            seconds.append(time.perf_counter()-t0)
                            masks[r] = m[0].astype(np.uint8)
                            scores.append(float(score[0]))
                        name = f'{arm}_{index:03d}_{r}.png'
                        Image.fromarray(masks[r]*255).save(folder/name)
                        files.append(name)
                    row['conditions'][arm] = dict(prompts=prompts, scores=scores, decoder_seconds=seconds,
                        diagnostics=mask_diagnostics(masks), valid_pair=bool((masks.sum((1, 2)) >= 16).all()))
        else:
            for arm in (('no_mask',) if args.stage == 'baseline' else ARMS[1:]):
                masks = None
                if args.stage == 'masked':
                    prior = read(args.output/'sam'/f'frame_{index:03d}.json')['conditions'][arm]
                    if not prior['valid_pair']:
                        row['conditions'][arm] = dict(status='empty_mask_pair_withheld')
                        continue
                    masks = np.stack([np.asarray(Image.open(args.output/'sam'/f'{arm}_{index:03d}_{r}.png'))//255 for r in range(2)]).astype(np.uint8)
                model.cfg.test_dataloader.dataset.pipeline = [copy.deepcopy(p) for p in pipeline if masks is not None or p['type'] != 'MaskBackground']
                captured.clear()
                start_calls = forward_calls[0]
                t0 = time.perf_counter()
                pred = inference_topdown(model, bgr, bboxes=np.asarray(row['boxes'], np.float32), masks=masks)
                seconds = time.perf_counter()-t0
                xy, fields = extract_predictions(pred)
                if len(captured) != 1 or captured[0].shape != (2, 3, 256, 192):
                    raise ValueError('Unexpected actual model input')
                row['conditions'][arm] = dict(status='predicted_unverified', xy=xy.tolist(), fields={k:v.tolist() for k, v in fields.items()},
                    input_sha256=[hashlib.sha256(a.tobytes()).hexdigest() for a in captured[0]],
                    backbone_forwards=forward_calls[0]-start_calls, seconds=seconds, diagnostics=diagnostics(xy, fields, task))
        save_case(folder, cp, index, row, files)
        print(f"{args.stage} {index+1}/42: {task['clip']} f{task['frame']}", flush=True)
    if args.stage != 'sam':
        hook.remove()
        forward_hook.remove()


def report(args):
    packet = load_packet(args.output, args.root)
    deps = {s:validate_dependency(args.output/s) for s in ('baseline', 'sam', 'masked')}
    summary = dict(scope=CLIPS, observations=42, initial_withheld=4, training_updates=0,
                   independent_accuracy=None, risk_warning=None, conditions={}, stage_sha256=deps)
    examples = []
    for clip in CLIPS:
        tasks = [t for t in packet['tasks'] if t['clip'] == clip]
        results = {arm:[] for arm in ARMS}
        for t in tasks:
            i = t['index']
            b = read(args.output/'baseline'/f'frame_{i:03d}.json')
            m = read(args.output/'masked'/f'frame_{i:03d}.json')
            for arm in ARMS:
                value = b['conditions'].get(arm) if arm == 'no_mask' else m['conditions'].get(arm)
                if value and value.get('status') == 'predicted_unverified':
                    results[arm].append(value)
            if t['slots'] and (i % 21) in (2, 10, 18):
                sheet = Image.new('RGB', (1920, 812), 'white')
                d = ImageDraw.Draw(sheet)
                rgb = cv2.cvtColor(image(t), cv2.COLOR_BGR2RGB)
                for col, arm in enumerate(ARMS):
                    value = b['conditions'].get(arm) if arm == 'no_mask' else m['conditions'].get(arm)
                    for r in range(2):
                        canvas = rgb.copy()
                        if arm != 'no_mask':
                            mask = np.asarray(Image.open(args.output/'sam'/f'{arm}_{i:03d}_{r}.png')) > 0
                            canvas[mask] = (.7*canvas[mask]+.3*np.array([50, 220, 120])).astype(np.uint8)
                        if value and value.get('status') == 'predicted_unverified':
                            xy = np.asarray(value['xy'][r])
                            for a, z in EDGES:
                                if all(0 <= xy[j,0] < 640 and 0 <= xy[j,1] < 360 for j in (a,z)):
                                    cv2.line(canvas, tuple(xy[a].round().astype(int)), tuple(xy[z].round().astype(int)), (255, 50, 40) if r else (20, 180, 255), 2)
                            for j in range(5,17):
                                if 0 <= xy[j,0] < 640 and 0 <= xy[j,1] < 360:
                                    cv2.circle(canvas, tuple(xy[j].round().astype(int)), 4, (255, 240, 0), -1)
                                    cv2.putText(canvas, str(j), tuple(xy[j].round().astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .4, (255,255,255), 1)
                        y = r*406
                        d.text((col*640+8, y+8), f"{clip} f{t['frame']} T{t['slots'][r]['track_id']} {arm} | NOT GT", fill='black')
                        sheet.paste(Image.fromarray(canvas), (col*640, y+32))
                name = f'compare_{clip}_{t["frame"]}.jpg'
                sheet.save(args.output/name, quality=95)
                examples.append(name)
        summary['conditions'][clip] = {}
        for arm, values in results.items():
            summary['conditions'][clip][arm] = dict(predicted_pairs=len(values), target_slots=2*len(values),
                in_image_knee_ankle=sum(v['diagnostics']['in_image_knee_ankle'] for v in values),
                model_visible_present_lower=sum(v['diagnostics']['model_visible_present_lower'] for v in values),
                near_same_named_lower=sum(v['diagnostics']['near_same_named_lower'] for v in values),
                median_own_upper_px=float(np.median([d['own_px'] for v in values for d in v['diagnostics']['upper_distance']])) if values else None,
                backbone_forwards=sum(v['backbone_forwards'] for v in values),
                median_model_batch_seconds=float(np.median([v['seconds'] for v in values])) if values else None)
    summary['examples'] = examples
    atomic_json(args.output/'summary.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['prepare', 'baseline', 'sam', 'masked', 'report'], required=True)
    parser.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    folder = args.output if args.stage in ('prepare', 'report') else args.output/args.stage
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder/'.running.lock'
    fd = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode('ascii'))
        os.close(fd)
        if args.stage == 'prepare':
            prepare(args.root, args.output)
        elif args.stage == 'report':
            report(args)
        else:
            run_stage(args)
    finally:
        lock.unlink()
