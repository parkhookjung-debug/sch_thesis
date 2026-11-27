"""Observed upper-track prompts -> SAM-pose2seg -> paired PMPose crop ablation."""
import argparse
import copy
import importlib.metadata
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

from recovery_probe import atomic_json, digest, read
import torso_temporal as temporal
import upper_identity as upper
from maskpose_probe import COMMIT, EDGES
from pmpose_probe import load_pmpose, MODEL_HASH as POSE_HASH, FIELDS
from pose_mask_refine import sam_predictor, SAM_HASH, mask_diagnostics

PLAN = [0, 7, 14, 20, 21, 27, 30, 31, 32, 33, 35, 41]
CONDITIONS = ('pair_box', 'mask_box', 'mask_conditioned')
SETTINGS = dict(plan=PLAN, arm='selective_recovery', upper_ids=[1, 2, 5, 0],
                max_prompts=3, minimum_prompts=2, pair_padding_scale=.75,
                mask_box_padding=.1, min_mask_pixels=16, mask_alpha=.25,
                upper_consistency_limit=.5, upper_rival_margin=.15,
                predicted_presence=.5, predicted_visibility=.5,
                mask_negative_prompts=False, mask_overlap_removal=False,
                model_estimates_not_ground_truth=True, automatic_deployment=False)
CODE = tuple(dict.fromkeys(('tracked_pose_refine.py', *upper.CODE, 'maskpose_probe.py',
                           'pmpose_probe.py', 'pose_mask_refine.py', 'cross_video_pose_probe.py',
                           'cross_video_mask_probe.py', 'topdown_pose_probe.py')))


def track_prompts(state, candidates, shape):
    anchors = state.get('observed_upper', {})
    if not state.get('seed_only'):
        col = state.get('candidate_index')
        if col is None:
            if anchors:
                raise ValueError('Missing ID carries observed points')
            return dict(xy=[], joint_ids=[], reason='no_current_upper_candidate')
        expected = upper.unique_anchors(candidates, shape)[col]
        if anchors != expected or not upper.has_upper_edge(candidates[col], anchors):
            raise ValueError('Track anchors not supported by current observations')
    h, w = shape[:2]
    keys = [str(j) for j in SETTINGS['upper_ids'] if str(j) in anchors][:3]
    points = [anchors[j] for j in keys]
    if len(points) < 2:
        return dict(xy=[], joint_ids=[], reason='insufficient_observed_upper')
    p = np.asarray(points, float)
    if p.shape != (len(points), 2) or not np.isfinite(p).all() or (p < 0).any() or (p[:, 0] >= w).any() or (p[:, 1] >= h).any():
        raise ValueError('Invalid prompt coordinates')
    if len(set(map(tuple, points))) != len(points):
        raise ValueError('Duplicate prompts')
    return dict(xy=points, joint_ids=keys, reason='observed_upper_not_verified', seed_assisted=state.get('seed_only', False))


def bounds(points, shape, pad):
    p = np.asarray(points, float)
    h, w = shape[:2]
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all() or not np.isfinite(pad) or pad < 0:
        raise ValueError('Invalid box geometry')
    lo = np.maximum([0, 0], np.floor(p.min(0)-pad)).astype(int)
    hi = np.minimum([w, h], np.ceil(p.max(0)+pad+1)).astype(int)
    if min(hi-lo) < 4:
        raise ValueError('Degenerate box')
    return [*lo.tolist(), *hi.tolist()]


def mask_box(mask):
    if mask.ndim != 2 or not set(np.unique(mask)) <= {0, 1}:
        raise ValueError('Expected binary mask')
    y, x = np.nonzero(mask)
    if len(x) < 16:
        return None
    pad = .1*max(np.ptp(x)+1, np.ptp(y)+1)
    return bounds(np.stack([x, y], axis=1), mask.shape, pad)


def upper_distance(xy, anchors, scale):
    # Only shoulders and nose are directly equivalent between OpenPose18 and body23.
    pairs = [(0, '0'), (6, '2'), (5, '5')]
    common = [(j, key) for j, key in pairs if key in anchors]
    if len(common) < 2:
        return None
    return float(np.mean([np.linalg.norm(xy[j]-anchors[key]) for j, key in common])/scale)


def diagnostics(xy, fields, state, rival, masks, row):
    own = upper_distance(xy, state['observed_upper'], state['scale'])
    other = upper_distance(xy, rival.get('observed_upper', {}), state['scale'])
    reasons = []
    if own is None:
        reasons.append('insufficient_upper_correspondences')
    elif own > .5:
        reasons.append('upper_disagreement')
    if other is not None and own is not None and other-own < .15:
        reasons.append('upper_owner_ambiguous')
    h, w = masks.shape[1:]
    lower = {}
    for j in range(11, 17):
        x, y = xy[j]
        flags = list(reasons)
        inside = 0 <= x < w and 0 <= y < h
        if not inside:
            flags.append('out_of_image')
        else:
            ix, iy = int(x), int(y)
            if not masks[row, iy, ix]:
                flags.append('outside_target_mask')
            if masks[1-row, iy, ix]:
                flags.append('inside_rival_mask')
        if fields['keypoints_probs'][j] < .5:
            flags.append('low_predicted_presence')
        if fields['keypoints_visible'][j] < .5:
            flags.append('low_predicted_visibility')
        lower[str(j)] = dict(xy=xy[j].tolist(), review_reasons=flags, owner_verified=False, measurement_eligible=False)
    return dict(upper_distance=own, rival_upper_distance=other, upper_review_reasons=reasons,
                lower=lower, no_flags_does_not_approve=True, identity_verified=False)


def verify(folder, expected):
    cp = read(folder/'progress.json')
    temporal.validate_progress(folder, cp, expected=expected)
    if cp['status'] != 'complete':
        raise ValueError('Incomplete source stage')
    return digest(folder/'progress.json')


def checkpoint(output, provenance):
    if (output/'progress.json').exists():
        cp = read(output/'progress.json')
        if cp['provenance'] != provenance:
            raise ValueError('Changed inputs/code; use new output')
        temporal.validate_progress(output, cp, expected=len(PLAN))
        return cp
    if any(p.name != '.running.lock' for p in output.iterdir()):
        raise ValueError('Nonempty output')
    cp = dict(provenance=provenance, status='in_progress', completed=[], files={})
    for name in CODE:
        shutil.copyfile(Path(__file__).with_name(name), output/name)
        cp['files'][name] = digest(output/name)
    atomic_json(output/'progress.json', cp)
    return cp


def mask_picture(rgb, masks, prompts, label):
    sheet = Image.new('RGB', (800, 760), 'white')
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), label+' | automatic tracked-upper prompts | NOT GT', fill='black')
    for row in range(2):
        canvas = rgb.copy()
        selected = masks[row].astype(bool)
        canvas[selected] = (.6*canvas[selected]+.4*np.array([0, 225, 140])).astype(np.uint8)
        for p in prompts[row]['xy']:
            cv2.circle(canvas, tuple(np.rint(p).astype(int)), 6, (255, 50, 40), -1)
        image = Image.fromarray(canvas)
        image.thumbnail((390, 670))
        sheet.paste(image, (row*400+(400-image.width)//2, 70))
        d.text((row*400+8, 35), 'AB'[row]+': '+prompts[row]['reason'], fill='black')
    return sheet


def pose_picture(rgb, record, obs, track):
    sheet = Image.new('RGB', (1600, 1000), 'white')
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), f"{obs['video']} frame {obs['frame']} | model candidates, not accepted poses", fill='black')
    colors = [(0, 210, 240), (245, 60, 60)]
    x0, y0, x1, y1 = record['pair_box']
    for slot, condition in enumerate(('paf_track', *CONDITIONS)):
        for row in range(2):
            canvas = rgb.copy()
            if condition == 'paf_track':
                col = track['states']['selective_recovery'][row]['candidate_index']
                if obs['observation'] == 0:
                    candidate = obs['seeds'][row]
                else:
                    candidate = obs['candidates'][col] if col is not None else None
                if candidate:
                    for j, point in enumerate(candidate['xy_openpose18']):
                        if point is not None:
                            cv2.circle(canvas, tuple(np.rint(point).astype(int)), 5, colors[row], -1)
                            cv2.putText(canvas, str(j), tuple(np.rint(point).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .45, (255,255,255), 1)
                status = 'raw PAF group' if candidate else 'no current candidate'
            else:
                pred = record['conditions'][condition][row]
                status = pred['status']
                if status == 'predicted_unverified':
                    xy = np.asarray(pred['xy'])
                    valid = (xy[:, 0]>=0)&(xy[:, 0]<rgb.shape[1])&(xy[:, 1]>=0)&(xy[:, 1]<rgb.shape[0])
                    for a, b in EDGES:
                        if valid[a] and valid[b]:
                            cv2.line(canvas, tuple(xy[a].round().astype(int)), tuple(xy[b].round().astype(int)), colors[row], 2)
                    for j in range(5, 17):
                        if valid[j]:
                            cv2.circle(canvas, tuple(xy[j].round().astype(int)), 5, colors[row], -1)
                            cv2.putText(canvas, str(j), tuple(xy[j].round().astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .45, (255,255,255), 1)
                    status = ','.join(pred['diagnostics']['upper_review_reasons']) or 'upper consistent; NOT verified'
            image = Image.fromarray(canvas[y0:y1, x0:x1])
            image.thumbnail((390, 390))
            left, top = slot*400, 50+row*470
            sheet.paste(image, (left+(400-image.width)//2, top+50))
            d.text((left+8, top), 'AB'[row]+': '+condition, fill='black')
            d.text((left+8, top+18), status[:55], fill='black')
    return sheet


def run(args):
    common = args.root/'data/derived/two_athlete'
    observations = common/'torso_temporal_observations_v1'
    tracks = common/'learned_identity_selective_v1'
    vendor = common/'vendor/BBoxMaskPose'
    git = lambda *p: subprocess.check_output(['git', '-C', str(vendor), *p], text=True).strip()
    if git('rev-parse', 'HEAD') != COMMIT or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Vendor changed')
    model_path = common/'models'/('SAM-pose2seg_hiera_b+.pt' if args.stage == 'sam' else 'PMPose-s-1.0.0.pth')
    model_sha = SAM_HASH if args.stage == 'sam' else POSE_HASH
    if digest(model_path) != model_sha:
        raise ValueError('Model changed')
    source_sha, track_sha = verify(observations, 42), verify(tracks, 42)
    if read(tracks/'progress.json')['provenance']['source'] != source_sha:
        raise ValueError('Tracking source mismatch')
    sam_dir, output = args.output/'sam', args.output/args.stage
    provenance = dict(stage=args.stage, source=source_sha, track=track_sha, settings=SETTINGS,
                      model=model_sha, vendor=COMMIT, conditions=list(CONDITIONS),
                      sam=verify(sam_dir, len(PLAN)) if args.stage == 'pose' else None,
                      code={n:digest(Path(__file__).with_name(n)) for n in CODE},
                      packages={n:importlib.metadata.version(n) for n in ('torch','numpy','opencv-python','Pillow')})
    if args.stage == 'pose':
        source = read(sam_dir/'progress.json')['provenance']
        if any(source[k] != provenance[k] for k in ('source', 'track', 'settings', 'code')):
            raise ValueError('SAM/pose input contract differs')
    cp = checkpoint(output, provenance)
    if cp['status'] == 'complete':
        print('Complete stage verified without inference')
        return
    if args.stage == 'sam':
        deps = common/'runtime/sam_pose2seg_v1'
        site.addsitedir(str(deps))
        sys.path.insert(0, str(deps))
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.stage == 'sam':
        predictor = sam_predictor(vendor, model_path)
    else:
        sys.path.insert(0, str(vendor))
        from mmpose.apis import inference_topdown
        model = load_pmpose(vendor, model_path)
        pipeline = copy.deepcopy(model.cfg.test_dataloader.dataset.pipeline)
        captured = []
        hook = model.data_preprocessor.register_forward_hook(lambda m, i, o: captured.append(o['inputs'].detach().cpu().numpy().copy()))
    for i in range(len(cp['completed']), min(len(PLAN), len(cp['completed'])+args.batch_size)):
        index = PLAN[i]
        obs = read(observations/f'frame_{index:03d}.json')
        track = read(tracks/f'frame_{index:03d}.json')
        states = track['states']['selective_recovery']
        bgr = cv2.imread(str(observations/obs['image']))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        seed = read(observations/f"frame_{obs['clip']*21:03d}.json")
        initial = read(tracks/f"frame_{obs['clip']*21:03d}.json")['states']['selective_recovery']
        points = [p for c in seed['seeds'] for p in c['xy_openpose18'] if p is not None]
        pair_box = bounds(points, rgb.shape, .75*max(s['scale'] for s in initial))
        prompts = [track_prompts(s, obs['candidates'], rgb.shape) for s in states]
        names = []
        record = dict(index=index, clip=obs['clip'], frame=obs['frame'], pts_s=obs['pts_s'],
                      pair_box=pair_box, prompts=prompts, identity_verified=False, measurement_eligible=False, accuracy=None)
        if args.stage == 'sam':
            masks = np.zeros((2, *rgb.shape[:2]), np.uint8)
            scores = [None, None]
            with torch.inference_mode():
                predictor.set_image(rgb)
                for row, prompt in enumerate(prompts):
                    if prompt['xy']:
                        m, score, _ = predictor.predict(point_coords=np.asarray(prompt['xy'],np.float32),
                            point_labels=np.ones(len(prompt['xy']), np.int32), box=None, multimask_output=False)
                        masks[row] = m[0].astype(np.uint8)
                        scores[row] = float(score[0])
            for row in range(2):
                name = f'mask_{i:03d}_{row}.png'
                Image.fromarray(masks[row]*255).save(output/name)
                names.append(name)
            record.update(mask_boxes=[mask_box(m) for m in masks], mask_diagnostics=mask_diagnostics(masks), model_scores=scores)
            pic = mask_picture(rgb, masks, prompts, f"{obs['video']} frame {obs['frame']}")
        else:
            prior = read(sam_dir/f'frame_{i:03d}.json')
            if any(prior[k] != record[k] for k in ('index','pair_box','prompts')):
                raise ValueError('SAM prompt/box mismatch')
            masks = np.stack([np.asarray(Image.open(sam_dir/f'mask_{i:03d}_{row}.png'))//255 for row in range(2)]).astype(np.uint8)
            record['conditions'] = {}
            input_sheet = Image.new('RGB', (600, 600), 'white')
            for slot, condition in enumerate(CONDITIONS):
                rows = [r for r in range(2) if prompts[r]['xy'] and (condition == 'pair_box' or prior['mask_boxes'][r] is not None)]
                results = [dict(status='no_current_upper_candidate' if not prompts[r]['xy'] else 'empty_mask', identity_verified=False, measurement_eligible=False) for r in range(2)]
                if rows:
                    boxes = np.asarray([pair_box if condition == 'pair_box' else prior['mask_boxes'][r] for r in rows], np.float32)
                    model.cfg.test_dataloader.dataset.pipeline = [p for p in pipeline if condition == 'mask_conditioned' or p['type'] != 'MaskBackground']
                    captured.clear()
                    predictions = inference_topdown(model, bgr, bboxes=boxes, masks=masks[rows] if condition == 'mask_conditioned' else None)
                    if len(predictions) != len(rows) or len(captured) != 1 or captured[0].shape != (len(rows), 3, 256, 192):
                        raise ValueError('Unexpected predictions/input shape')
                    actual = np.clip(captured[0].transpose(0,2,3,1)*[58.395,57.12,57.375]+[123.675,116.28,103.53],0,255).round().astype(np.uint8)
                    for local, row in enumerate(rows):
                        p = predictions[local].pred_instances
                        xy = np.asarray(p.keypoints[0])
                        fields = {k:np.asarray(getattr(p,k))[0] for k in FIELDS}
                        if xy.shape != (23,2) or not np.isfinite(xy).all() or any(v.shape != (23,) or not np.isfinite(v).all() or (v<0).any() or (v>1).any() for v in fields.values()):
                            raise ValueError('Invalid model estimates')
                        if not np.array_equal(fields['keypoint_scores'], fields['keypoints_oks']):
                            raise ValueError('Unexpected PMPose score semantics')
                        results[row] = dict(status='predicted_unverified', xy=xy.tolist(), fields={k:v.tolist() for k,v in fields.items()}, box=boxes[local].tolist(),
                            diagnostics=diagnostics(xy, fields, states[row], states[1-row], masks, row), identity_verified=False, measurement_eligible=False)
                        name = f'input_{i:03d}_{condition}_{row}.png'
                        Image.fromarray(actual[local]).save(output/name)
                        names.append(name)
                        input_sheet.paste(Image.fromarray(actual[local]), (slot*200, row*290+30))
                        ImageDraw.Draw(input_sheet).text((slot*200, row*290+8), condition+' '+ 'AB'[row], fill='black')
                record['conditions'][condition] = results
            name = f'inputs_{i:03d}.png'
            input_sheet.save(output/name)
            names.append(name)
            pic = pose_picture(rgb, record, obs, track)
        name = f'frame_{i:03d}.jpg'
        pic.save(output/name, quality=95)
        names.append(name)
        temporal.save_case(output, cp, i, record, names)
        print(f'{args.stage} {i+1}/{len(PLAN)}: {obs["video"]} frame {obs["frame"]}', flush=True)
    if args.stage == 'pose':
        hook.remove()
    if len(cp['completed']) == len(PLAN):
        rows = [read(output/f'frame_{i:03d}.json') for i in range(len(PLAN))]
        summary = dict(frames=len(PLAN), source_indices=PLAN, accuracy=None, identity_verified=False, measurement_eligible=False)
        if args.stage == 'sam':
            summary.update(masks_inferred=sum(bool(p['xy']) for r in rows for p in r['prompts']), pair_ious=[r['mask_diagnostics']['pair_mask_iou'] for r in rows])
        else:
            summary['conditions'] = {c:dict(predicted=sum(p['status']=='predicted_unverified' for r in rows for p in r['conditions'][c]),
                upper_no_flag=sum(p['status']=='predicted_unverified' and not p['diagnostics']['upper_review_reasons'] for r in rows for p in r['conditions'][c]),
                lower_no_flag=sum(not joint['review_reasons'] for r in rows for p in r['conditions'][c] if p['status']=='predicted_unverified' for joint in p['diagnostics']['lower'].values())) for c in CONDITIONS}
        temporal.finish(output, cp, summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['sam','pose'], required=True)
    parser.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= len(PLAN):
        parser.error('batch-size must be 1..12')
    directory = args.output/args.stage
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory/'.running.lock'
    fd = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode('ascii'))
        os.close(fd)
        run(args)
    finally:
        lock.unlink()
