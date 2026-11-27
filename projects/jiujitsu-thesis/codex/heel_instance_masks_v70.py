"""Automatic pose-guided segmentation prompts; no verified body ownership."""
import copy
import numpy as np

CONDITIONS=('rtmo_upper','pmpose_upper','pmpose_all','pmpose_upper_negative')
METHODS=('input_rtmw','maskpose_no_mask','appearance_history_025',*CONDITIONS,'pmpose_no_mask')
SETTINGS=dict(schema='heel-instance-mask-v70-r2',conditions=list(CONDITIONS),mask_alpha=.25,
    maximum_positive_points=3,maximum_negative_points=3,
    upper_indices=list(range(13)),rtmo_response_min=.3,
    pmpose_presence_min=.5,pmpose_visibility_min=.5,point_separation_px=2.,
    negative_positive_separation_px=12.,mask_minimum_area_px=16,
    selection='finite in-image ranked automatic RTMO response or PMPose visibility; stable joint-index tie break',
    sam_box_prompt=False,sam_multimask_output=False,
    masks='independent binary predicted masks, overlap permitted, not ground truth',
    no_prompt='zero mask, no decoder query; missing pair masks yield no new pose for that condition',
    pose='same frozen MaskPose/boxes/192x256/flip_test as v69; alpha=.25; no stronger masking',
    no_pair='preserve old unassigned singleton candidates exactly',
    torso_mapping='unchanged human mapping for scoring only',
    reference='same 12 repeatedly used development frames, not an independent test',
    training_steps=0,anatomical_side_verified=False,persistent_ids=False,
    measurement_eligible=False,model_promoted=False,clinical_warning=False)


def ranked_points(person,source,upper=True):
    xy=np.asarray(person['xy'],float)
    count=17 if source=='rtmo' else 23 if source=='pmpose' else 0
    if not count or xy.shape!=(count,2) or not np.isfinite(xy).all():
        raise ValueError('Finite native body17 or merged body23 required')
    if source=='rtmo':
        quality=np.asarray(person['scores'],float)
        allowed=np.isfinite(quality)&(quality>=.3)
    else:
        quality=np.asarray(person['visibility'],float); presence=np.asarray(person['presence'],float)
        if presence.shape!=(23,) or quality.shape!=(23,) or not np.isfinite(presence).all() or not np.isfinite(quality).all() or ((presence<0)|(presence>1)).any() or ((quality<0)|(quality>1)).any():
            raise ValueError('Actual probability fields required, never score fallback')
        allowed=(quality>=.5)&(presence>=.5)
    if quality.shape!=(count,): raise ValueError('Quality field size differs')
    eligible=[i for i in (range(13) if upper else range(count)) if allowed[i]
        and 0<=xy[i,0]<640 and 0<=xy[i,1]<360]
    eligible.sort(key=lambda i:(-quality[i],i))
    chosen=[]
    for i in eligible:
        if all(np.linalg.norm(xy[i]-xy[j])>=2. for j in chosen): chosen.append(i)
        if len(chosen)==3: break
    return dict(joints=chosen,xy=xy[chosen].tolist(),quality=quality[chosen].tolist(),
        basis='raw_response_not_visibility' if source=='rtmo' else 'predicted_visibility_not_verified_visibility',
        identity_verified=False)


def prompt_pair(people,pmpose,condition):
    if condition not in CONDITIONS or len(people)!=2 or len(pmpose)!=2:
        raise ValueError('Two automatic poses and known prompt condition required')
    source='rtmo' if condition=='rtmo_upper' else 'pmpose'
    targets=people if source=='rtmo' else pmpose
    chosen=[ranked_points(p,source,condition!='pmpose_all') for p in targets]
    result=[]
    for slot,c in enumerate(chosen):
        negative=[]; negative_joints=[]
        if condition=='pmpose_upper_negative' and c['xy']:
            for j,xy in zip(chosen[1-slot]['joints'],chosen[1-slot]['xy']):
                if all(np.linalg.norm(np.asarray(xy)-p)>=12. for p in c['xy']):
                    negative.append(xy); negative_joints.append(j)
        result.append(dict(positive=copy.deepcopy(c),xy=c['xy']+negative,
            labels=[1]*len(c['xy'])+[0]*len(negative),negative_joints=negative_joints,
            valid=bool(c['xy']),selected_by='automatic_models_no_human_points',identity_verified=False))
    return result


def mask_diagnostics(masks,prompts):
    masks=np.asarray(masks)
    if masks.shape!=(2,360,640) or masks.dtype!=np.uint8 or not set(np.unique(masks))<={0,1} or len(prompts)!=2:
        raise ValueError('Two native binary masks and automatic prompts required')
    area=[int(m.sum()) for m in masks]; intersection=int((masks[0]&masks[1]).sum())
    union=int((masks[0]|masks[1]).sum()); coverage=[]
    for slot,p in enumerate(prompts):
        own=[]; other=[]
        for x,y in p['positive']['xy']:
            own.append(bool(masks[slot,int(y),int(x)])); other.append(bool(masks[1-slot,int(y),int(x)]))
        coverage.append(dict(own_positive_covered=own,rival_mask_covers_own_positive=other))
    available=all(p['valid'] for p in prompts) and min(area)>=16
    return dict(area_px=area,intersection_px=intersection,pair_iou=intersection/union if union else None,
        prompt_coverage=coverage,pose_available=available,segmentation_accuracy=None,
        reason='unverified_pair_masks' if available else 'missing_prompt_or_empty_mask',identity_verified=False)


def combine(old,people,poses,pmpose=None):
    from heel_mask_candidates_v69 import lower_points
    result={n:copy.deepcopy(old[n]) for n in METHODS[:3]}
    if not people:
        if poses or pmpose: raise ValueError('No pair must not yield conditioned poses')
        result.update({n:copy.deepcopy(old['input_rtmw']) for n in METHODS[3:]})
        return result
    if set(poses)!=set(CONDITIONS): raise ValueError('All fixed conditions required')
    for name,pair in poses.items(): result[name]=lower_points(pair) if pair is not None else []
    result['pmpose_no_mask']=[dict(p,source='current_pmpose_box_slot_not_verified_athlete')
        for p in lower_points(pmpose)] if pmpose is not None else []
    return result
