"""Unverified appearance-conditioned pose regeneration, not visibility recovery."""
import copy
import numpy as np
from lower_owner_evaluate_v16 import candidates

CONDITIONS = {
    'no_mask': (None, 0.),
    'geometry_025': ('geometry_current', .25),
    'appearance_current_025': ('graph_current', .25),
    'appearance_history_025': ('graph_history', .25),
    'geometry_050': ('geometry_current', .5),
    'appearance_history_050': ('graph_history', .5),
}
METHODS = ('input_rtmw', *CONDITIONS, 'appearance_history_025_torso_gate')
SETTINGS = dict(schema='heel-mask-candidate-v69',model='official MaskPose-s-1.1.0',
    input_wh=[192,256],flip_test=True,seed=0,cpu_threads=4,
    conditions={n:dict(map=m,alpha=a) for n,(m,a) in CONDITIONS.items()},
    mask='suppress only finite rival-preferred graph cells; ambiguous/unreachable cells unchanged',
    relative_cost_margin=.10,native_cell_size=10,mask_resolution='nearest 36x64 to 360x640',
    boxes='unchanged selected current RTMO detector boxes',
    lower_policy='finite in-image positive raw response; not calibrated visibility',
    torso_gate=dict(min_common=2,score_floor=.3,own_median_max_px=32.,other_margin_min_px=8.),
    no_pair='retain existing unassigned singleton candidates; never force second person',
    source='same 12 development frames as v68; no human coordinates in predictions',
    prediction_owner='input box slot only; not verified persistent athlete ID',
    mask_segmentation_accuracy=None,training_steps=0,independent_test=False,
    anatomical_side_verified=False,measurement_eligible=False,clinical_warning=False)


def rival_suppression(costs):
    x=np.asarray(costs,float)
    if x.shape!=(2,2304) or np.isnan(x).any() or np.isneginf(x).any() or (x<0).any():
        raise ValueError('Two nonnegative finite-or-unreachable cost grids required')
    finite=np.isfinite(x).all(0)
    masks=np.ones((2,2304),np.uint8)
    for owner in (0,1):
        gap=np.zeros(2304)
        gap[finite]=(x[owner,finite]-x[1-owner,finite])/(x[:,finite].sum(0)+1e-8)
        masks[owner,finite & (gap>=.10)]=0
    return np.repeat(np.repeat(masks.reshape(2,36,64),10,axis=1),10,axis=2)


def boxes(people):
    if len(people)!=2:
        raise ValueError('Exactly two automatic box hypotheses required')
    result=np.asarray([p['box_xyxy'] for p in people],float)
    if result.shape!=(2,4) or not np.isfinite(result).all() or (result[:,2:]<=result[:,:2]).any():
        raise ValueError('Finite positive current boxes required')
    return result.tolist()


def lower_points(poses):
    if len(poses)!=2:
        raise ValueError('Two input-slot poses required')
    for p in poses:
        xy=np.asarray(p['xy'],float); s=np.asarray(p['scores'],float)
        if xy.shape!=(23,2) or s.shape!=(23,) or not np.isfinite(xy).all() or not np.isfinite(s).all():
            raise ValueError('Finite merged-body23 pose required')
    return [dict(p,identity_verified=False,measurement_eligible=False,
        source='current_maskpose_box_slot_not_verified_athlete') for p in candidates(poses)]


def torso_consistency(poses,people):
    if len(poses)!=2 or len(people)!=2:
        raise ValueError('Two current poses/anchors required')
    records=[]
    for slot,p in enumerate(poses):
        xy=np.asarray(p['xy'],float); score=np.asarray(p['scores'],float)
        distances=[]
        for original in people:
            o=np.asarray(original['xy'],float); s=np.asarray(original['scores'],float)
            common=[j for j in (5,6,11,12) if np.isfinite(xy[j]).all() and np.isfinite(o[j]).all()
                and np.isfinite(score[j]) and np.isfinite(s[j]) and score[j]>=.3 and s[j]>=.3
                and 0<=xy[j,0]<640 and 0<=xy[j,1]<360 and 0<=o[j,0]<640 and 0<=o[j,1]<360]
            distances.append(float(np.median(np.linalg.norm(xy[common]-o[common],axis=1))) if len(common)>=2 else None)
        own,other=distances[slot],distances[1-slot]
        ok=own is not None and other is not None and own<=32. and other-own>=8.
        records.append(dict(input_slot=slot,consistent=ok,own_median_px=own,
            other_median_px=other,physical_identity_verified=False))
    return records


def predictions(original,people,variants):
    result={'input_rtmw':copy.deepcopy(original)}
    if not people:
        if variants:
            raise ValueError('No pair must not produce conditioned poses')
        result.update({n:copy.deepcopy(original) for n in METHODS[1:]})
        return result,[]
    boxes(people)
    if set(variants)!=set(CONDITIONS):
        raise ValueError('All fixed conditions required')
    for n,p in variants.items():
        result[n]=lower_points(p)
    gate=torso_consistency(variants['appearance_history_025'],people)
    accepted={r['input_slot'] for r in gate if r['consistent']}
    result['appearance_history_025_torso_gate']=[copy.deepcopy(p)
        for p in result['appearance_history_025'] if p['slot'] in accepted]
    return result,gate
