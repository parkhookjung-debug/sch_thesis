"""Licensed AI weak regions, isolated from unlicensed video annotation candidates."""
from pathlib import Path
import hashlib
import math
import cv2
import numpy as np
import torch

from ai_owner_inspect import SELECTED
from ai_owner_model import KINDS, SETTINGS, grouped
from buctd_domain import verify
from buctd_domain_data import select_pairs, training_pixels, letterbox
from buctd_core import prepare_inputs
from recovery_probe import read, digest


def validate_seed(seed):
    if seed.get('schema_version')!=1 or seed.get('label_origin')!='AI_visual_approximate_regions_not_expert_GT':
        raise ValueError('Separate AI weak region route required')
    if seed.get('publisher_license')!='CC BY-NC-SA 4.0' or seed.get('source_url')!='https://www2.vicos.si/resources/jiujitsu/':
        raise ValueError('Not the screened publisher dataset')
    if seed.get('independent_ground_truth') is not False or seed.get('identity_verified') is not False or seed.get('all_sources_training_only') is not True:
        raise ValueError('AI regions must not become independent ground truth')
    if seed.get('no_multicamera_fusion') is not True or seed.get('side')!='unknown' or seed.get('pool')!='ViCoS_BJJ:unresolved_subject_pool':
        raise ValueError('Changed single-camera side-free unresolved subject scope')
    if seed.get('risk_label') is not None or seed.get('clinical_joint_angles') is not None:
        raise ValueError('No clinical labels from approximate regions')
    frames=seed.get('frames',[])
    if tuple(f['image_id'] for f in frames)!=SELECTED:
        raise ValueError('Expected the eight individually inspected frames')
    for f in frames:
        if not f['points']:raise ValueError('No visible weak labels')
        counts={}
        for p in f['points']:
            if len(p)!=5:raise ValueError('Invalid region')
            owner,kind,x,y,radius=p
            if type(owner) is not int or owner not in (0,1) or kind not in KINDS:
                raise ValueError('Invalid local owner or kind')
            if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in (x,y,radius)):
                raise ValueError('Nonfinite AI region')
            if not(0<=x<640 and 0<=y<360 and 1<=radius<=16):
                raise ValueError('AI region outside inspected coordinate space')
            counts[(owner,kind)]=counts.get((owner,kind),0)+1
            if counts[(owner,kind)]>2:raise ValueError('At most two unordered points per kind')
        for kind,x,y in f['uncertain']:
            if kind not in KINDS or not(0<=x<640 and 0<=y<360):
                raise ValueError('Invalid withheld candidate')
    return dict(images=len(frames),video_sequences=len(set(f['image_id'][:2] for f in frames)),
        visible_AI_regions=sum(len(f['points']) for f in frames),
        owner_uncertain_excluded=sum(len(f['uncertain']) for f in frames),
        independent_subject_groups_verified=False,independent_ground_truth=False)


def base_contract(root,domain):
    from weak_adaptation import validate_scope
    scope=read(root/'config/weak_training_scope_v1.json');validate_scope(scope)
    cp=verify(domain/'cache')
    if cp['status']!='complete' or cp['actual_model_forwards']!=108:
        raise ValueError('Complete previously audited frozen feature cache required')
    prepared=read(domain/'prepared.json')
    pairs,pub=select_pairs(root)
    if pairs!=prepared['pairs'] or pub!=prepared['publisher_source']:
        raise ValueError('Publisher/raw training source changed')
    contract=cp['provenance']['contract']
    if digest(domain/'prepared.json')!=contract['prepared_sha256']:
        raise ValueError('Changed previous prepared data')
    for section in ('code','dependency_code'):
        for name,expected in contract[section].items():
            if digest(Path(__file__).with_name(name))!=expected:
                raise ValueError('Changed frozen feature input code')
    return pairs,cp,dict(cache_progress_sha256=digest(domain/'cache/progress.json'),
        prepared_sha256=digest(domain/'prepared.json'),publisher_source=pub,
        scope_sha256=digest(root/'config/weak_training_scope_v1.json'),
        model_sha256=cp['provenance']['model_sha256'])


def flip_region_xy(xy,shape):
    """Mirror raw pixels before letterbox; odd resize padding is not symmetric."""
    h,w=shape
    resized_width=max(1,round(w*min(640/w,360/h)))
    offset=(640-resized_width)//2
    return np.array([resized_width+2*offset-1-xy[0],xy[1]],dtype=float)


def partial_maps(points):
    target=torch.zeros(2,2,96,72);mask=torch.zeros_like(target)
    yy,xx=torch.meshgrid(torch.arange(96),torch.arange(72),indexing='ij')
    sigma=2.
    for p in points:
        x,y=p['heatmap_xy'].tolist()
        if not(0<=x<=71 and 0<=y<=95):raise ValueError('Approximate region outside shared crop')
        distance=(xx-x).square()+(yy-y).square()
        region=(distance<=(3*sigma)**2).float()
        gaussian=torch.exp(-distance/(2*sigma*sigma))*region
        o,k=p['owner'],p['kind']
        target[o,k]=torch.maximum(target[o,k],gaussian)
        mask[o,k]=torch.maximum(mask[o,k],region)
    return target,mask


def mark_ranking(points):
    for p in points:
        rivals=[q for q in points if q['owner']!=p['owner'] and q['kind']==p['kind']]
        nearest=min((float(torch.linalg.vector_norm(p['heatmap_xy']-q['heatmap_xy'])) for q in rivals),default=None)
        p['rival_minimum_heatmap_px']=nearest
        p['ranking_eligible']=nearest is not None and nearest>=SETTINGS['minimum_rival_separation_heatmap_px']


def prepare_entry(pair,row,flip,old,api):
    rgb,boxes,xy,_,condition=training_pixels(pair,flip)
    if condition[:,11:].any() or not np.array_equal(boxes[0],boxes[1]):
        raise ValueError('Lower target leakage or unequal ownership crops')
    if old['role']!='weak_train' or old['weak_train_only'] is not True or old['image_id']!=pair['image_id'] or old['flip']!=flip:
        raise ValueError('External or mismatched cached optimizer input')
    inp=prepare_inputs(rgb,boxes,xy,condition,api,'prenet')
    hashes=[hashlib.sha256(v.tobytes()).hexdigest() for v in inp[0]]
    if hashes!=old['input_sha256'] or old['condition_valid']!=condition.tolist() or old['boxes']!=boxes.tolist():
        raise ValueError('RGB/upper prompts no longer reproduce the frozen cache')
    h,w=pair['rows'][0]['height'],pair['rows'][0]['width']
    _,factor,offset=letterbox(np.zeros((h,w,3),dtype=np.uint8))
    points=[]
    for owner,kind,x,y,radius in row['points']:
        display_xy=np.array([x,y],float)
        # Reject labels on zero padding rather than silently learning background.
        raw=(display_xy+.5-offset)/factor-.5
        if not(0<=raw[0]<w and 0<=raw[1]<h):raise ValueError('AI marker on letterbox padding')
        if flip:display_xy=flip_region_xy(display_xy,(h,w))
        transform=api[2].get_affine_transform(inp[1][owner],inp[2][owner],0,[288,384])
        hm=api[2].affine_transform(display_xy,transform)/4.
        points.append(dict(owner=owner,kind=KINDS[kind],heatmap_xy=torch.tensor(hm,dtype=torch.float32),
            display_xy=display_xy.tolist(),side='unknown',AI_marker_radius_px=radius,
            label_origin='AI_visual_approximate_regions_not_expert_GT'))
    mark_ranking(points)
    targets,mask=partial_maps(points)
    return dict(role='licensed_AI_weak_train',weak_train_only=True,image_id=pair['image_id'],
        image_sha256=pair['image_sha256'],flip=flip,points=points,targets=targets,mask=mask,
        teacher_grouped=grouped(old['teacher']),input_sha256=hashes,
        independent_ground_truth=False,identity_verified=False,anatomical_side_known=False)


def gpu_entry(entry,old):
    if entry['role']!='licensed_AI_weak_train' or entry['weak_train_only'] is not True or entry['independent_ground_truth'] is not False:
        raise ValueError('Only quarantined licensed AI weak entries may optimize')
    if old['role']!='weak_train' or old['weak_train_only'] is not True or old['image_id']!=entry['image_id'] or old['flip']!=entry['flip']:
        raise ValueError('External cache cannot enter optimizer')
    result={k:entry[k].cuda() for k in ('targets','mask','teacher_grouped')}
    result['features']=old['features'].cuda()
    result['points']=[dict(p,heatmap_xy=p['heatmap_xy'].cuda()) for p in entry['points']]
    return result
