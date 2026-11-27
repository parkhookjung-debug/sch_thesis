"""Current single-candidate observations without inventing a second athlete or ID."""
import copy
import numpy as np
LOWER={13:'knee',14:'knee',15:'ankle',16:'ankle'}

SETTINGS=dict(primary='v16_rtmw_selected_unchanged',eligible='v12 unknown and exactly one native retained detection',
    input='current native detector box',force_two=False,joint_fusion=False,manual_prompt=False,
    auxiliary_has_owner=False,auxiliary_has_identity=False,auxiliary_has_velocity=False,
    lower_policy='same v16 finite in-image positive-response diagnostic',
    independent_test=False,training_steps=0,measurement_eligible=False)


def choose(pair,native):
    if pair['task']!=native['task']:raise ValueError('Same current task required')
    if pair['selected_people']:
        if len(pair['selected_people'])!=2:raise ValueError('Selected pair must have two current observations')
        return dict(status='preserve_primary_pair',person=None)
    if pair['scope']!='unknown':raise ValueError('Unexpected empty pair scope')
    people=native['retained_people']
    if len(people)!=1:return dict(status='no_single_current_candidate',person=None)
    p=people[0]
    if p.get('search_only') or p.get('imputed_measurement'):raise ValueError('Only real current detection allowed')
    xy=np.asarray(p['xy'],float);s=np.asarray(p['scores'],float)
    if xy.shape!=(17,2) or s.shape!=(17,) or not np.isfinite(xy).all() or not np.isfinite(s).all():raise ValueError('Current COCO17 observation contract')
    return dict(status='auxiliary_single_unverified',person=copy.deepcopy(p))


def lower(person,framekey):
    xy=np.asarray(person['xy'],float);s=np.asarray(person['scores'],float)
    if xy.ndim!=2 or xy.shape[1]!=2 or len(xy) not in (17,133) or s.shape!=(len(xy),):raise ValueError('Single real body/wholebody pose required')
    result=[]
    for j,kind in LOWER.items():
        p=xy[j]
        if np.isfinite(p).all() and np.isfinite(s[j]) and s[j]>0 and 0<=p[0]<640 and 0<=p[1]<360:
            result.append(dict(slot='aux_single/'+framekey,joint=j,kind=kind,xy=p.tolist(),raw_response=float(s[j]),
                owner=None,identity_verified=False,measurement_eligible=False,velocity=None,
                source='current_single_candidate_not_selected_athlete_pair'))
    return result


def merge(primary,auxiliary,scope):
    if primary:
        if auxiliary:raise ValueError('Never add auxiliary points to an existing primary pair')
        return copy.deepcopy(primary)
    if scope!='unknown' and auxiliary:raise ValueError('Auxiliary restricted to previously unknown frames')
    return copy.deepcopy(auxiliary)
