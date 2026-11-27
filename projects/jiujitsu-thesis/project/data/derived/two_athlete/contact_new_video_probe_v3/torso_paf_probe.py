"""Whole-body PAF grouping and unverified upper-body association diagnostics."""
import argparse
from collections import Counter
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

from recovery_probe import atomic_json, digest, read

COMMIT = 'd23c284b09acf27a163e1febd511e7482cac25ed'
MODEL_SHA = '517c86f769c6636583083f1467e3d212a0006c27109edb3aeffc19a79622d411'
MODEL_URL = 'https://download.01.org/opencv/openvino_training_extensions/models/human_pose_estimation/checkpoint_iter_370000.pth'
CODE = ('torso_paf_probe.py', 'recovery_probe.py')
EDGES = ((1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8),
         (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (1, 0),
         (0, 14), (14, 16), (0, 15), (15, 17), (2, 16), (5, 17))
PAF_IDS = ((12, 13), (20, 21), (14, 15), (16, 17), (22, 23), (24, 25),
           (0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (28, 29),
           (30, 31), (34, 35), (32, 33), (36, 37), (18, 19), (26, 27))
COCO_TO_OPEN = {0: 0, 1: 15, 2: 14, 3: 17, 4: 16, 5: 5, 6: 2,
                7: 6, 8: 3, 9: 7, 10: 4, 11: 11, 12: 8,
                13: 12, 14: 9, 15: 13, 16: 10}
SETTINGS = dict(height=368, stride=8, upsample=4, cpu_threads=4,
                association_max_cost=.12, association_margin=.035,
                paf_min=.05, paf_fraction=.8, points_per_limb=10,
                conditions=['full', 'pair_roi'], roi_margin=30)


def coco_pose(xy, scores, width, height):
    xy, scores = np.asarray(xy), np.asarray(scores)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 17 or scores.shape != (len(xy),):
        raise ValueError('Invalid COCO body input')
    points = [None] * 18
    for source, target in COCO_TO_OPEN.items():
        p = xy[source]
        if np.isfinite(p).all() and np.isfinite(scores[source]) and scores[source] > 0 and 0 <= p[0] < width and 0 <= p[1] < height:
            points[target] = p.astype(float).tolist()
    if points[2] is not None and points[5] is not None:
        points[1] = np.mean([points[2], points[5]], axis=0).tolist()
    return points


def to_map(point, scale, pad, offset):
    return ((np.asarray(point, dtype=float) - offset) * scale + [pad[1], pad[0]]) / 2


def to_image(point, scale, pad, offset):
    return (np.asarray(point, dtype=float) * 2 - [pad[1], pad[0]]) / scale + offset


def affinity(field, start, end):
    """Audit a candidate using the author's directional sampling criterion."""
    if start is None or end is None:
        return dict(supported=False, reason='missing_endpoint', mean=None, fraction=0.)
    a, b = np.asarray(start, float), np.asarray(end, float)
    h, w = field.shape[:2]
    if (a.shape != (2,) or b.shape != (2,) or not np.isfinite([a, b]).all()
            or any(not (0 <= p[0] < w and 0 <= p[1] < h) for p in (a, b))):
        return dict(supported=False, reason='outside_field', mean=None, fraction=0.)
    vector = b - a
    norm = np.linalg.norm(vector)
    if norm < 1e-6:
        return dict(supported=False, reason='degenerate', mean=None, fraction=0.)
    samples = np.rint(np.linspace(a, b, SETTINGS['points_per_limb'])).astype(int)
    samples[:, 0] = np.clip(samples[:, 0], 0, w-1)
    samples[:, 1] = np.clip(samples[:, 1], 0, h-1)
    evidence = field[samples[:, 1], samples[:, 0]] @ (vector / (norm + 1e-6))
    if not np.isfinite(evidence).all():
        raise ValueError('Nonfinite affinity evidence')
    valid = evidence > SETTINGS['paf_min']
    fraction = float(valid.mean())
    value = float((evidence * valid).sum() / (valid.sum() + 1e-6))
    supported = fraction > SETTINGS['paf_fraction'] and value > 0
    return dict(supported=bool(supported), reason='field_support' if supported else 'weak_field',
                mean=value, fraction=fraction)


def chain_audit(points, pafs):
    edges = {}
    for index in (0, 1, 6, 7, 8, 9, 10, 11):
        a, b = EDGES[index]
        edges[str(index)] = affinity(pafs[:, :, PAF_IDS[index]], points[a], points[b])
    torso = all(edges[str(i)]['supported'] for i in (0, 1))
    legs = {}
    for side, path in (('right', (6, 7, 8)), ('left', (9, 10, 11))):
        legs[side] = dict(torso_and_chain_supported=torso and all(edges[str(i)]['supported'] for i in path),
                          chain_supported=all(edges[str(i)]['supported'] for i in path),
                          edge_ids=list(path), measurement_eligible=False)
    return dict(shoulder_neck_supported=torso, edges=edges, legs=legs)


def assign_upper(cost, max_cost=.12, margin=.035):
    """One-to-one assignment with abstention; costs contain no lower-body data."""
    from scipy.optimize import linear_sum_assignment
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2 or cost.shape[0] != 2 or np.isnan(cost).any() or (cost < 0).any():
        raise ValueError('Expected two nonnegative upper-body cost rows')
    n = cost.shape[1]
    result = [dict(target=t, candidate_index=None, decision='abstain', reason='no_unique_upper_match',
                   identity_verified=False) for t in ('A', 'B')]
    augmented = np.concatenate([np.where(np.isfinite(cost), cost, 1e6), np.full((2, 2), max_cost)], axis=1)
    rows, cols = linear_sum_assignment(augmented)
    for row, col in zip(rows, cols):
        if col >= n or cost[row, col] >= max_cost:
            continue
        other = np.delete(cost[row], col)
        own_alternative = min(max_cost, float(other.min())) if len(other) else max_cost
        competitor = float(cost[1-row, col])
        if min(own_alternative, competitor) - cost[row, col] < margin:
            result[row]['reason'] = 'ambiguous_upper_match'
            continue
        result[row].update(candidate_index=int(col), decision='unverified_upper_body_candidate',
                           reason='unique_upper_match', normalized_cost=float(cost[row, col]))
    return result


def upper_costs(references, candidates, boxes):
    costs = np.full((2, len(candidates)), np.inf)
    for row, reference in enumerate(references):
        if any(reference[j] is None for j in (1, 2, 5)):
            continue
        scale = np.linalg.norm(np.asarray(boxes[row][2:]) - boxes[row][:2])
        if scale <= 0:
            raise ValueError('Degenerate reference box')
        for col, candidate in enumerate(candidates):
            if any(candidate[j] is None for j in (1, 2, 5)):
                continue
            a, b = np.array([reference[j] for j in (1, 2, 5)]), np.array([candidate[j] for j in (1, 2, 5)])
            costs[row, col] = float(np.linalg.norm(a-b, axis=1).mean() / scale)
    return costs


def shared_candidate_ids(entries):
    counts = Counter(int(k) for entry in entries for k in entry[:18] if k >= 0)
    return [any(k >= 0 and counts[int(k)] > 1 for k in entry[:18]) for entry in entries]


def verify(output, state):
    for name, sha in state['files'].items():
        if Path(name).name != name or digest(output/name) != sha:
            raise ValueError('Changed artifact: ' + name)
    if len(set(state['completed'])) != len(state['completed']) or not set(state['completed']) <= set(range(12)):
        raise ValueError('Invalid completion indices')
    if state['status'] == 'complete' and len(state['completed']) != 12:
        raise ValueError('Premature completion')


def preview(rgb, references, candidates, associations, label):
    sheet = Image.new('RGB', (1200, 760), 'white')
    for slot, poses in enumerate((references, candidates)):
        pic = Image.fromarray(rgb.copy())
        draw = ImageDraw.Draw(pic)
        for i, points in enumerate(poses):
            color = ['#00bcd4', '#f44336', '#88bb22', '#cc66cc'][i % 4]
            for a, b in EDGES[:17]:
                if points[a] is not None and points[b] is not None:
                    draw.line([tuple(points[a]), tuple(points[b])], fill=color, width=4)
            for j, p in enumerate(points):
                if p is not None:
                    x, y = p
                    draw.ellipse((x-4, y-4, x+4, y+4), fill=color)
                    draw.text((x+4, y), str(j), fill='white', stroke_width=1, stroke_fill='black')
            if points[1] is not None:
                draw.text(tuple(points[1]), ('input ' + 'AB'[i]) if slot == 0 else 'candidate '+str(i),
                          fill='white', stroke_width=1, stroke_fill='black')
        pic.thumbnail((580, 630))
        sheet.paste(pic, (slot*600+(600-pic.width)//2, 58))
    d = ImageDraw.Draw(sheet)
    d.text((10, 8), label+' | developer diagnostic, NOT accuracy or verified ID', fill='black')
    d.text((10, 30), 'Existing full-body MaskPose | neck derived from shoulders', fill='black')
    d.text((610, 30), 'Automatic whole-body PAF groups | no forced two-person count', fill='black')
    for i, a in enumerate(associations):
        d.text((10, 706+i*20), f"{a['target']}: {a['decision']} ; candidate={a['candidate_index']} ; {a['reason']}", fill='black')
    return sheet


def run(args):
    root, output = args.root.resolve(), args.output.resolve()
    common = root/'data/derived/two_athlete'
    vendor = common/'vendor/lightweight-openpose'
    model_path = common/'models/lightweight_openpose_370000.pth'
    git = lambda *x: subprocess.check_output(['git', '-C', str(vendor), *x], text=True).strip()
    if digest(model_path) != MODEL_SHA or git('rev-parse', 'HEAD') != COMMIT or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Model/vendor mismatch')
    baseline = common/'cross_video_pose_v1'
    old = read(baseline/'checkpoint.json')
    tasks = read(baseline/'boxes_snapshot.json')['tasks']
    if old['status'] != 'complete' or len(tasks) != 6:
        raise ValueError('Complete six-frame baseline required')
    images, refs, hashes = [], [], {}
    for i, task in enumerate(tasks):
        name = f'frame_{i:05d}.json'
        if digest(baseline/name) != old['completed'][str(i)]:
            raise ValueError('Changed baseline output')
        record = read(baseline/name)
        if (record['video_id'], record['source_frame_index']) != (task['video_id'], task['frame']):
            raise ValueError('Frame mismatch')
        batch = root/'data/derived/video_batch_v1'/task['video_id']
        source = next(s for s in read(batch/'receipt.json')['samples'] if s['source_frame_index'] == task['frame'])
        path = batch/source['file']
        if digest(path) != record['raw_image_sha256']:
            raise ValueError('Changed raw image')
        images.append(path)
        refs.append(record)
        hashes[str(i)] = dict(image=digest(path), baseline=digest(baseline/name))
    provenance = dict(model_sha256=MODEL_SHA, model_url=MODEL_URL, vendor_commit=COMMIT,
                      vendor_python_hashes={p.relative_to(vendor).as_posix(): digest(p) for p in vendor.rglob('*.py')},
                      tasks=tasks, inputs=hashes, settings=SETTINGS,
                      code_hashes={n: digest(Path(__file__).with_name(n)) for n in CODE},
                      packages={n: importlib.metadata.version(n) for n in ('torch', 'numpy', 'scipy', 'opencv-python')},
                      identity_anchors='existing unverified MaskPose shoulders; no manual point edits',
                      accuracy=None, automatic_tracking=False, split='development_only')
    cp = output/'progress.json'
    if cp.exists():
        state = read(cp)
        if state['provenance'] != provenance:
            raise ValueError('Changed inputs/settings/code; use new output')
        verify(output, state)
        if state['status'] == 'complete':
            print('Whole-body connection packet verified without inference.')
            return
    else:
        if any(p.name != '.running.lock' for p in output.iterdir()):
            raise ValueError('Nonempty output')
        state = dict(provenance=provenance, status='in_progress', completed=[], files={})
        for n in CODE:
            shutil.copyfile(Path(__file__).with_name(n), output/n)
            state['files'][n] = digest(output/n)
        atomic_json(cp, state)
    import torch
    sys.path.insert(0, str(vendor))
    from models.with_mobilenet import PoseEstimationWithMobileNet
    from modules.keypoints import extract_keypoints, group_keypoints, BODY_PARTS_KPT_IDS, BODY_PARTS_PAF_IDS
    from demo import infer_fast
    if tuple(map(tuple, BODY_PARTS_KPT_IDS)) != EDGES or tuple(map(tuple, BODY_PARTS_PAF_IDS)) != PAF_IDS:
        raise ValueError('Unexpected skeleton schema')
    torch.set_num_threads(SETTINGS['cpu_threads'])
    model = PoseEstimationWithMobileNet().eval()
    weights = torch.load(model_path, map_location='cpu', weights_only=True)['state_dict']
    target = model.state_dict()
    if any(k not in weights or weights[k].shape != v.shape for k, v in target.items()):
        raise ValueError('Missing trained tensor; no random fallback')
    extras = [k for k in weights if k not in target]
    if any(not k.startswith(('refinement_stages.1.', 'refinement_stages.2.')) for k in extras):
        raise ValueError('Unexpected unused model weights')
    model.load_state_dict({k: weights[k] for k in target}, strict=True)
    captured = []
    hook = model.register_forward_pre_hook(lambda m, inp: captured.append(inp[0].detach().cpu().numpy().copy()))
    try:
        for case in [i for i in range(12) if i not in state['completed']][:args.max_cases]:
            index, condition = case//2, SETTINGS['conditions'][case % 2]
            task, old_record = tasks[index], refs[index]
            image = cv2.imread(str(images[index]))
            h, w = image.shape[:2]
            boxes = np.asarray(task['boxes'], float)
            if condition == 'full':
                crop = [0, 0, w, h]
            else:
                crop = [max(0, int(boxes[:, 0].min())-30), max(0, int(boxes[:, 1].min())-30),
                        min(w, int(boxes[:, 2].max())+30), min(h, int(boxes[:, 3].max())+30)]
            x1, y1, x2, y2 = crop
            captured.clear()
            start = time.perf_counter()
            with torch.inference_mode():
                heatmaps, pafs, scale, pad = infer_fast(model, image[y1:y2, x1:x2], 368, 8, 4, True)
            inference_seconds = time.perf_counter()-start
            if len(captured) != 1 or heatmaps.shape[2] != 19 or pafs.shape[2] != 38 or not np.isfinite(heatmaps).all() or not np.isfinite(pafs).all():
                raise ValueError('Invalid captured model output')
            count, typed = 0, []
            for j in range(18):
                count += extract_keypoints(heatmaps[:, :, j].copy(), typed, count)
            entries, keypoints = group_keypoints(typed, pafs)
            shared = shared_candidate_ids(entries)
            candidates, rows = [], []
            for k, entry in enumerate(entries):
                mapped = [None if key < 0 else keypoints[int(key), :2].astype(float).tolist() for key in entry[:18]]
                points = [None if p is None else to_image(p, scale, pad, [x1, y1]).tolist() for p in mapped]
                audit = chain_audit(mapped, pafs)
                rows.append(dict(index=k, xy_openpose18=points, joint_ids=entry[:18].astype(int).tolist(),
                                 grouped_score=float(entry[-2]), shared_keypoint=shared[k], audit=audit,
                                 identity_verified=False))
                candidates.append(points)
            references = [coco_pose(old_record['xy'][k], old_record['scores'][k], w, h) for k in range(2)]
            costs = upper_costs(references, candidates, boxes)
            associations = assign_upper(costs)
            for a in associations:
                k = a['candidate_index']
                if k is not None and shared[k]:
                    a.update(candidate_index=None, decision='abstain', reason='shared_joint_between_groups')
                k = a['candidate_index']
                a['supported_legs'] = [] if k is None else [s for s, v in rows[k]['audit']['legs'].items() if v['torso_and_chain_supported']]
                a['measurement_eligible'] = False
            baseline_audits = [chain_audit([None if p is None else to_map(p, scale, pad, [x1, y1]).tolist() for p in points], pafs) for points in references]
            stem = f'case_{case:02d}'
            raw_name, input_name, view_name = stem+'.npz', stem+'_input.png', stem+'.jpg'
            np.savez_compressed(output/raw_name, heatmaps=heatmaps, pafs=pafs, model_input=captured[0],
                                entries=entries, keypoints=keypoints, scale=scale, pad=np.array(pad), crop=np.array(crop))
            bgr = np.clip(captured[0][0].transpose(1, 2, 0)*256+128, 0, 255).round().astype(np.uint8)
            Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(output/input_name)
            preview(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), references, candidates, associations,
                    f"{task['video_id']} {task['frame']} | {condition}").save(output/view_name, quality=95)
            record = dict(case=case, task=task, condition=condition, crop=crop,
                          inference_seconds=inference_seconds, total_seconds=time.perf_counter()-start,
                          candidates=rows, upper_body_associations=associations,
                          upper_costs=[[None if not np.isfinite(v) else float(v) for v in row] for row in costs],
                          baseline_chain_audits=baseline_audits, accuracy=None,
                          independent_validation=False, automatic_identity_tracking=False,
                          measurement_eligible=False, actual_input_shape=list(captured[0].shape),
                          weights_loaded=len(target), training_only_extra_weights=len(extras))
            atomic_json(output/(stem+'.json'), record)
            for name in (raw_name, input_name, view_name, stem+'.json'):
                state['files'][name] = digest(output/name)
            state['completed'].append(case)
            atomic_json(cp, state)
            print(f"Saved {case+1}/12: {condition}, groups={len(rows)}, upper matches={sum(a['candidate_index'] is not None for a in associations)}", flush=True)
    finally:
        hook.remove()
    if len(state['completed']) == 12:
        summaries = {}
        for condition in SETTINGS['conditions']:
            records = [read(output/f'case_{i:02d}.json') for i in range(12) if SETTINGS['conditions'][i % 2] == condition]
            summaries[condition] = dict(frames=6, grouped_people=[len(r['candidates']) for r in records],
                unverified_upper_matches=sum(a['candidate_index'] is not None for r in records for a in r['upper_body_associations']),
                assigned_supported_leg_chains=sum(len(a['supported_legs']) for r in records for a in r['upper_body_associations']),
                baseline_supported_leg_chains=sum(v['torso_and_chain_supported'] for r in records for a in r['baseline_chain_audits'] for v in a['legs'].values()),
                inference_seconds=sum(r['inference_seconds'] for r in records))
        atomic_json(output/'summary.json', dict(conditions=summaries, image_inferences=12,
                    accuracy=None, identity_accuracy=None, automatic_deployment=False,
                    note='Counts are model support diagnostics, not correctness or recognition rates.'))
        state['files']['summary.json'] = digest(output/'summary.json')
        state['status'] = 'complete'
        atomic_json(cp, state)
    print(state['status'], len(state['completed']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('data/derived/two_athlete/torso_paf_v1'))
    parser.add_argument('--max-cases', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.max_cases <= 12:
        parser.error('Use 1..12 cases')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output/'.running.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode('ascii'))
        os.close(fd)
        run(args)
    finally:
        lock.unlink()
