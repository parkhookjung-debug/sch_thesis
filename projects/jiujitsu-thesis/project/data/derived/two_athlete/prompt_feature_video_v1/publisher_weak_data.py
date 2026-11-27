"""Separate publisher weak-target route; never re-label these rows reviewed_bjj."""
import copy
from pathlib import Path

import cv2
import numpy as np
from recovery_probe import digest, read

FLIP17 = [0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15]


def checked_path(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError('Relative source path required')
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError('Source path escapes root')
    return path


def validate_decision(row, width, height):
    box = np.asarray(row.get('bbox_xyxy'), dtype=float)
    if (box.shape != (4,) or not np.isfinite(box).all()
            or not (0 <= box[0] < box[2] <= width-1 and 0 <= box[1] < box[3] <= height-1)):
        raise ValueError('Invalid developer crop')
    keep = row.get('keep_indices')
    if (not isinstance(keep, list) or not keep or len(set(keep)) != len(keep)
            or any(type(j) is not int or not 0 <= j < 17 for j in keep)):
        raise ValueError('Explicit unique COCO17 weak-channel selection required')
    if not all(isinstance(row.get(k), str) and row[k].strip() for k in ('owner_hypothesis', 'hold_reason')):
        raise ValueError('Developer decision explanation required')


def weak_targets23(row, threshold):
    if type(threshold) not in (int, float) or not np.isfinite(threshold):
        raise ValueError('Finite display-score threshold required, not a probability')
    width, height = row.get('width'), row.get('height')
    if any(type(v) is not int or v < 1 for v in (width, height)):
        raise ValueError('Invalid dimensions')
    validate_decision(row, width, height)
    points = row.get('keypoints')
    if not isinstance(points, list) or len(points) != 17:
        raise ValueError('COCO17 publisher points required')
    xy = np.zeros((1,23,2), dtype=np.float32)
    weights = np.zeros((1,23), dtype=np.float32)
    reasons = []
    x1, y1, x2, y2 = row['bbox_xyxy']
    for j, point in enumerate(points):
        value = np.asarray(point.get('xy'), dtype=float)
        score = point.get('publisher_score')
        if (value.shape != (2,) or not np.isfinite(value).all()
                or type(score) not in (int,float) or not np.isfinite(score)):
            raise ValueError('Malformed weak label')
        if point.get('visibility') is not None or point.get('label_origin') != 'publisher_auto_pose_with_manual_selection':
            raise ValueError('Publisher uncertainty/origin changed')
        xy[0,j] = value
        blockers = []
        if j not in row['keep_indices']:
            blockers.append('developer_hold')
        if not (0 <= value[0] <= width-1 and 0 <= value[1] <= height-1):
            blockers.append('outside_image')
        if not (x1 <= value[0] <= x2 and y1 <= value[1] <= y2):
            blockers.append('outside_developer_crop')
        if score < threshold:
            blockers.append('below_experiment_score_threshold')
        weights[0,j] = not blockers
        reasons.append(blockers)
    if not np.isfinite(xy).all():
        raise ValueError('Float32 conversion overflow')
    return xy, weights, reasons


def flip_sample(row, image):
    if image.shape != (row['height'],row['width'],3):
        raise ValueError('Flip image dimensions differ')
    result = copy.deepcopy(row)
    width = row['width']
    result['keypoints'] = [copy.deepcopy(row['keypoints'][j]) for j in FLIP17]
    for point in result['keypoints']:
        point['xy'][0] = width - 1 - point['xy'][0]
    result['keep_indices'] = sorted(FLIP17.index(j) for j in row['keep_indices'])
    x1,y1,x2,y2 = row['bbox_xyxy']
    # Pixel-center corners match the pinned MMPose flip_bbox convention.
    result['bbox_xyxy'] = [width-1-x2,y1,width-1-x1,y2]
    return result, np.ascontiguousarray(image[:,::-1])


def load_candidates(packet, review_path):
    packet = Path(packet).resolve(strict=True)
    review = read(review_path)
    if (review.get('schema_version') != 1
            or review.get('reviewer_kind') != 'AI_developer_nonblind_quality_screen_not_expert_GT'
            or digest(packet/'manifest.json') != review.get('source_manifest_sha256')
            or review.get('optimization_authorized') is not False):
        raise ValueError('Candidate-only review contract changed')
    manifest = read(packet/'manifest.json')
    for name, sha in manifest['files'].items():
        if digest(checked_path(packet, name)) != sha:
            raise ValueError('Source packet changed')
    source = read(packet/'candidates.json')
    if source.get('dataset_kind') != 'publisher_weak_pretraining_candidates':
        raise ValueError('Wrong dataset route')
    decisions = {}
    for decision in review.get('rows', []):
        key = (decision.get('image_id'), decision.get('publisher_instance_id'))
        if key in decisions:
            raise ValueError('Duplicate developer decision')
        decisions[key] = decision
    expected = {(r['image_id'],s['publisher_instance_id']) for r in source['rows'] for s in r['subjects']}
    if set(decisions) != expected:
        raise ValueError('Missing or foreign developer decision')
    rows, images = [], {}
    for original in source['rows']:
        path = checked_path(packet, original['image_file'])
        if digest(path) != original['image_sha256']:
            raise ValueError('Image checksum mismatch')
        image = cv2.imread(str(path))
        if image is None or image.shape != (original['height'],original['width'],3):
            raise ValueError('Image dimensions differ')
        for subject in original['subjects']:
            key = (original['image_id'],subject['publisher_instance_id'])
            decision = decisions[key]
            row = dict(sample_id=':'.join(key), image_id=key[0], publisher_instance_id=key[1],
                       image_file=original['image_file'], image_sha256=original['image_sha256'],
                       width=original['width'],height=original['height'],keypoints=copy.deepcopy(subject['keypoints']),
                       bbox_xyxy=decision['bbox_xyxy'],keep_indices=decision['keep_indices'],
                       owner_hypothesis=decision['owner_hypothesis'],hold_reason=decision['hold_reason'],
                       group_ids=[original['conservative_subject_pool_group']],
                       split='development_quarantine', dataset_kind='publisher_weak_pretraining_candidates',
                       global_athlete_id=None, identity_verified=False, training_eligible=False)
            weak_targets23(row, review['score_threshold'])
            rows.append(row)
            images[row['sample_id']] = image
    return rows, images, review


def prepare_official(model, pipeline, row, image, threshold):
    from mmengine.dataset import pseudo_collate
    xy, weights, reasons = weak_targets23(row, threshold)
    if not weights.any():
        raise ValueError('No weak supervision; skip this sample')
    info = copy.deepcopy(model.dataset_meta)
    # The official codec calls this field visible; here it carries only a loss mask.
    # Source metadata visibility stays null and is never rewritten.
    info.update(img=image.copy(), bbox=np.asarray([row['bbox_xyxy']],dtype=np.float32),
                bbox_score=np.ones(1,dtype=np.float32), keypoints=xy, keypoints_visible=weights)
    packed = pipeline(info)
    data = model.data_preprocessor(pseudo_collate([packed]),training=False)
    sample = data['data_samples'][0]
    encoded = sample.gt_instance_labels.keypoint_weights.detach().cpu().numpy()
    if (encoded.shape != weights.shape or not np.isfinite(encoded).all()
            or np.any(encoded[weights == 0] != 0) or not np.count_nonzero(encoded)):
        raise ValueError('Weak loss-mask contract failed after official codec')
    return data, weights, reasons
