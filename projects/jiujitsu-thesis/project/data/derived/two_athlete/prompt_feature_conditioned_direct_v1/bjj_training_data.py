"""Reviewed visible-only COCO17 contract; synthetic fixtures never become BJJ GT."""
import hashlib
from pathlib import Path
import re

import cv2
import numpy as np

from recovery_probe import digest
from training_readiness import readiness_blockers, validate_group_splits


def targets23(points, width, height):
    if not isinstance(points, list) or len(points) != 17:
        raise ValueError('Exactly 17 COCO body labels required')
    xy = np.zeros((1,23,2), dtype=np.float32)
    weights = np.zeros((1,23), dtype=np.float32)
    for j, point in enumerate(points):
        if not isinstance(point, dict) or point.get('visibility') not in ('visible','occluded','out_of_frame','unlabeled'):
            raise ValueError('Explicit reviewed visibility required')
        if point['visibility'] != 'visible':
            if point.get('xy') is not None:
                raise ValueError('Non-visible coordinates must be null in this visible-only trainer')
            continue
        value = np.asarray(point.get('xy'), dtype=float)
        if value.shape != (2,) or not np.isfinite(value).all() or not (0 <= value[0] < width and 0 <= value[1] < height):
            raise ValueError('Visible point is invalid or outside image')
        xy[0,j] = value
        weights[0,j] = 1
    if not weights.any():
        raise ValueError('No observed target; refuse zero-supervision sample')
    return xy, weights


def validate_manifest(manifest, root):
    if manifest.get('schema_version') != 1 or manifest.get('dataset_kind') != 'reviewed_bjj':
        raise ValueError('Reviewed BJJ manifest required; candidates/smoke are not GT')
    rows = manifest.get('rows', [])
    if not rows or not {'train','validation'} <= {r.get('split') for r in rows}:
        raise ValueError('Reviewed train and validation splits required')
    validate_group_splits(rows)
    root = Path(root).resolve(strict=True)
    ids, hashes, athletes, images = set(), {}, {}, {}
    for row in rows:
        sample_id = row.get('sample_id')
        if not isinstance(sample_id,str) or not sample_id.strip() or sample_id in ids:
            raise ValueError('Unique sample IDs required')
        ids.add(sample_id)
        if row.get('task') != 'body_pose_no_mask' or row.get('label_origin') != 'human_reviewed':
            raise ValueError('Only human-reviewed no-mask body training is implemented')
        for key in ('athlete_id','review_reference','usage_reference'):
            if not isinstance(row.get(key),str) or not row[key].strip():
                raise ValueError('Missing provenance: '+key)
        athlete = row['athlete_id']
        if athlete in athletes and athletes[athlete] != row['split']:
            raise ValueError('Athlete leakage across splits')
        athletes[athlete] = row['split']
        reviewers = row.get('reviewer_ids')
        if not isinstance(reviewers,list) or not reviewers or any(not isinstance(v,str) or not v.strip() for v in reviewers):
            raise ValueError('Reviewer metadata required; not proof of label accuracy')
        width, height = row.get('width'), row.get('height')
        if any(type(v) is not int or v < 1 for v in (width,height)):
            raise ValueError('Invalid dimensions')
        box = np.asarray(row.get('bbox_xyxy'),dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all() or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            raise ValueError('Invalid athlete crop')
        targets23(row.get('keypoints'),width,height)
        relative = row.get('image_file')
        if not isinstance(relative,str) or Path(relative).is_absolute():
            raise ValueError('Image path must be relative to explicit data root')
        path = (root/relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError('Image escapes data root')
        expected = row.get('image_sha256','')
        if not re.fullmatch('[0-9a-f]{64}',expected) or digest(path) != expected:
            raise ValueError('Image checksum differs')
        if expected in hashes and hashes[expected] != row['split']:
            raise ValueError('Duplicate image leakage across splits')
        hashes[expected] = row['split']
        im = cv2.imread(str(path))
        if im is None or im.shape != (height,width,3):
            raise ValueError('Image decode/dimensions mismatch')
        images[sample_id] = im
    return rows, images


def synthetic_fixture():
    rows, images = [], {}
    for i, split in enumerate(('train','train','validation')):
        im = np.random.default_rng(719+i).integers(0,50,(256,192,3),dtype=np.uint8)
        points = []
        for j in range(17):
            x, y = 36 + (j%4)*36 + i, 38 + (j//4)*39
            visible = j not in (1,4,8)
            points.append({'xy':[x,y] if visible else None,'visibility':'visible' if visible else 'unlabeled'})
            if visible:
                cv2.circle(im,(x,y),5,(50+j*9,150,220),-1)
        key = f'fixture_{i}'
        rows.append({'sample_id':key,'split':split,'width':192,'height':256,
                     'bbox_xyxy':[12,12,181,245],'keypoints':points,
                     'label_origin':'procedural_fixture_not_human_pose',
                     'pixel_sha256':hashlib.sha256(im.tobytes()).hexdigest()})
        images[key] = im
    return {'schema_version':1,'dataset_kind':'synthetic_smoke','not_bjj_training':True,'rows':rows}, images


def candidate_audit(candidates):
    rows = candidates.get('items',[])
    return {'purpose':'readiness_metadata_only_not_annotation_validation','images':len(rows),
            'eligible_images':sum(not readiness_blockers(row) for row in rows),
            'items':[{'image_id':row.get('image_id'),'blockers':readiness_blockers(row)} for row in rows],
            'bjj_optimizer_steps':0,'labels_automatically_approved':False}
