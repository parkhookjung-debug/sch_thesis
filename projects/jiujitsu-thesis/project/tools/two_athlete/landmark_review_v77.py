"""v77 evaluation annotation schema (docs/eval_protocol_v76.md + v77 position field); never approves ground truth."""
import argparse
import math
from pathlib import Path

from tracking_review import read

JOINTS = ('left_knee', 'right_knee', 'left_ankle', 'right_ankle')
OCCLUSION = ('unreviewed', 'L0', 'L1', 'L2', 'L3')   # visible / self-occluded / opponent-occluded / out-of-frame-or-undecidable
IDENTITY = ('unreviewed', 'identifiable', 'uncertain', 'not_visible')
POSITIONS = (None, 'ashi_garami', 'outside_ashi', 'saddle', 'fifty_fifty', 'other_entanglement', 'non_entanglement')
SCHEMA = 'eval-annotation-v77'


def blank_frame(image):
    i = image['source_frame_index']
    return dict(source_frame_index=i, decoded_pts_s=image['decoded_pts_s'], image=f'frames/{i:05d}.png',
                review_status='pending', shot_or_replay_transition=None, position_name=None, notes='',
                athletes=[dict(athlete_id=a, identity_visibility='unreviewed', body_box=None, lr_uncertain=False,
                               keypoints={j: dict(xy=None, occlusion='unreviewed') for j in JOINTS}) for a in ('A', 'B')])


def blank_review(manifest):
    return dict(schema=SCHEMA, source_sha256=manifest['source_sha256'], source_group=manifest.get('source_group'),
                reviewer_id=None, not_ground_truth=True, model_overlay_shown=False,
                frames=[blank_frame(im) for im in manifest['images']])


def finite(v):
    return type(v) in (int, float) and math.isfinite(v)


def inside(xy, ref):
    return isinstance(xy, list) and len(xy) == 2 and all(finite(v) for v in xy) and 0 <= xy[0] < ref['width'] and 0 <= xy[1] < ref['height']


def validate_review(review, manifest):
    if review.get('schema') != SCHEMA or review.get('source_sha256') != manifest['source_sha256']:
        raise ValueError('Schema or source mismatch')
    if review.get('not_ground_truth') is not True:
        raise ValueError('This validator cannot approve ground truth')
    frames, refs = review['frames'], manifest['images']
    if len(frames) != len(refs):
        raise ValueError('Frame count mismatch')
    stats = dict(frames=len(frames), complete_frames=0, points_with_xy=0, unreviewed_points=0,
                 occlusion={k: 0 for k in OCCLUSION}, positions_set=0, body_boxes=0)
    for f, ref in zip(frames, refs):
        i = f['source_frame_index']
        if i != ref['source_frame_index'] or f['decoded_pts_s'] != ref['decoded_pts_s'] or f['image'] != f'frames/{i:05d}.png':
            raise ValueError('Frame provenance mismatch')
        if f['review_status'] not in ('pending', 'complete', 'needs_adjudication'):
            raise ValueError('Unknown review status')
        if f['shot_or_replay_transition'] not in (None, True, False):
            raise ValueError('Transition must be boolean or null')
        if f.get('position_name') not in POSITIONS:
            raise ValueError('Unknown position name')
        if not isinstance(f.get('notes'), str) or len(f['notes']) > 4000:
            raise ValueError('Invalid notes')
        stats['positions_set'] += f['position_name'] is not None
        athletes = f['athletes']
        if [a['athlete_id'] for a in athletes] != ['A', 'B']:
            raise ValueError('Expected athletes A and B')
        complete = f['review_status'] == 'complete'
        if complete and (not isinstance(review.get('reviewer_id'), str) or not review['reviewer_id'].strip()
                         or f['shot_or_replay_transition'] is None or f['position_name'] is None):
            raise ValueError('Complete frame requires reviewer, transition and position decisions')
        for a in athletes:
            ident = a['identity_visibility']
            if ident not in IDENTITY or (complete and ident == 'unreviewed'):
                raise ValueError('Invalid or incomplete identity review')
            if type(a.get('lr_uncertain')) is not bool:
                raise ValueError('lr_uncertain must be boolean')
            box = a.get('body_box')
            if box is not None:
                if (not isinstance(box, list) or len(box) != 4 or not all(finite(v) for v in box)
                        or not 0 <= box[0] < box[2] <= ref['width'] or not 0 <= box[1] < box[3] <= ref['height']):
                    raise ValueError('Invalid body box')
                if ident != 'identifiable':
                    raise ValueError('Body box requires an identifiable athlete')
                stats['body_boxes'] += 1
            if complete and ident == 'identifiable' and box is None:
                raise ValueError('Complete frame requires a body box for each identifiable athlete')
            if set(a['keypoints']) != set(JOINTS):
                raise ValueError('Expected knees and ankles only')
            for p in a['keypoints'].values():
                occ, xy = p['occlusion'], p['xy']
                if occ not in OCCLUSION or (complete and occ == 'unreviewed'):
                    raise ValueError('Invalid or incomplete occlusion review')
                if xy is not None:
                    if occ not in ('L0', 'L1', 'L2') or ident != 'identifiable' or not inside(xy, ref):
                        raise ValueError('Coordinates require L0/L1/L2, a known owner and in-frame values')
                    stats['points_with_xy'] += 1
                elif occ == 'L0' and complete:
                    raise ValueError('Visible (L0) point requires coordinates in a complete frame')
                stats['occlusion'][occ] += 1
                stats['unreviewed_points'] += occ == 'unreviewed'
        stats['complete_frames'] += complete
    return dict(stats, ground_truth_approved=False, accuracy=None)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--review', type=Path, required=True); p.add_argument('--manifest', type=Path, required=True)
    a = p.parse_args(); print(validate_review(read(a.review), read(a.manifest)))
