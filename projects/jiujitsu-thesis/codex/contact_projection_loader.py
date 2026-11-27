"""Read-only SMPL projection candidates, separate from visible or reviewed labels."""
from pathlib import Path

import numpy as np

from harmony_contact_packet import verify, BODY_MAP
from recovery_probe import read


def candidate_tensors(row):
    width,height=row['width'],row['height']
    if type(width) is not int or type(height) is not int or min(width,height)<=0:
        raise ValueError('Invalid dimensions')
    if (row['training_eligible'] is not False or row['identity_verified'] is not False
            or row['label_origin']!='publisher_multi_view_model_derived'
            or row['source']['camera']!='cam01' or row['split']!='development_quarantine'):
        raise ValueError('Candidate scope changed')
    subjects=row['body_candidates']
    if len(subjects)!=2 or [s['publisher_instance_id'] for s in subjects]!=['aria01','aria02']:
        raise ValueError('Unexpected source identities')
    xy=np.zeros((2,23,2),np.float32)
    available=np.zeros((2,23),bool)
    for i,subject in enumerate(subjects):
        if (subject['training_eligible'] is not False or subject['identity_verified'] is not False
                or subject['training_loss_weights']!=[0]*17 or len(subject['keypoints'])!=17
                or any(p is not None for p in subject['keypoints'][:5])):
            raise ValueError('Unapproved supervision change')
        for source,target in BODY_MAP:
            point=subject['keypoints'][target]
            value=np.asarray(point['xy'],dtype=np.float32)
            if (value.shape!=(2,) or not np.isfinite(value).all() or point['source_index']!=source
                    or point['visibility'] is not None or point['confidence'] is not None
                    or point['origin']!='publisher_smpl_projection_not_manual_landmark'):
                raise ValueError('Projection semantics changed')
            inside=bool(0<=value[0]<width and 0<=value[1]<height)
            if inside!=point['in_image']:
                raise ValueError('Image-bound flag mismatch')
            xy[i,target]=value
            available[i,target]=inside
    # Availability is a format/geometric mask, NEVER a visible-point loss weight.
    return dict(xy=xy,candidate_available=available,loss_weights=np.zeros((2,23),np.float32),
                visibility_known=np.zeros((2,23),bool),identity_verified=False,
                group=row['conservative_subject_pool_group'],source=row['source'])


def load_packet(path):
    path=Path(path).resolve(strict=True)
    cp=read(path/'checkpoint.json')
    verify(path,cp)
    if cp['status']!='complete':
        raise ValueError('Incomplete packet')
    rows=[read(path/f'sample_{i:02d}.json') for i in cp['completed']]
    return [(r,candidate_tensors(r)) for r in rows]


def require_trainable(tensors):
    if not np.any(tensors['loss_weights']>0):
        raise ValueError('Projection candidates have no approved supervision; choose an explicit weak-label policy first')
    raise ValueError('This read-only candidate loader never authorizes training')
