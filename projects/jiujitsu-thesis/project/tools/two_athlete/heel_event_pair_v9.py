"""Conservative interaction-pair ranking and exclusive-leg guards, not verified IDs."""
from itertools import combinations
import numpy as np
from heel_event_body_v8 import points,SIDES

SETTINGS=dict(max_candidates=8,minimum_distinct_upper_torso=.30,
              max_center_distance_torso=2.5,max_mutual_hand_body_distance_torso=2.,
              mutual_distance_weight=.3,scale_difference_weight=.15,
              minimum_pair_cost_margin=.25,hip_owner_margin_px=8.,
              joint_conflict_floor_px=4.,joint_conflict_torso=.05,
              force_two=False,learned=False,identity_verified=False,contact_verified=False)


def torso(person):
    xy,valid=points(person,17)
    upper=[k for k in (5,6,11,12) if valid[k]]
    lengths=[np.linalg.norm(xy[s]-xy[h]) for s,h in ((5,11),(6,12)) if valid[s] and valid[h]]
    if len(upper)<2 or not any(k in (5,6) for k in upper) or not lengths:return None
    scale=float(np.mean(lengths))
    if not 20<=scale<=240:return None
    return dict(xy=xy,valid=valid,upper=upper,center=xy[upper].mean(0),scale=scale)


def pair_option(a,b,i,j):
    if a is None or b is None:return None
    scale=(a['scale']+b['scale'])/2
    common=[k for k in a['upper'] if k in b['upper']]
    if len(common)<2:return None
    distinct=float(np.linalg.norm(a['xy'][common]-b['xy'][common],axis=1).mean()/scale)
    if distinct<.30:return None
    center=float(np.linalg.norm(a['center']-b['center'])/scale)
    if center>2.5:return None
    distances=[]
    for actor,target in ((a,b),(b,a)):
        wrists=[k for k in (9,10) if actor['valid'][k]]
        support=[k for k in (5,6,11,12,13,14,15,16) if target['valid'][k]]
        if not wrists or not support:return None
        distances.append(float(min(np.linalg.norm(actor['xy'][w]-target['xy'][p]) for w in wrists for p in support)/scale))
    mutual=float(np.mean(distances))
    if mutual>2.:return None
    scale_penalty=abs(float(np.log(a['scale']/b['scale'])))
    cost=center+.3*mutual+.15*scale_penalty
    return dict(indices=[i,j],cost=float(cost),center_distance_torso=center,
                mutual_hand_body_distance_torso=mutual,distinct_upper_torso=distinct,
                physical_pair_verified=False)


def select_pair(people):
    if not 2<=len(people)<=8:return dict(status='unknown_candidate_count',selected_indices=None,options=[])
    descriptions=[torso(p) for p in people]
    options=[r for i,j in combinations(range(len(people)),2) if (r:=pair_option(descriptions[i],descriptions[j],i,j)) is not None]
    options.sort(key=lambda r:(r['cost'],r['indices']))
    if not options:return dict(status='unknown_interaction_support',selected_indices=None,options=[])
    margin=None if len(options)==1 else options[1]['cost']-options[0]['cost']
    if margin is not None and margin<.25:
        return dict(status='unknown_ambiguous_pair',selected_indices=None,cost_margin=margin,options=options)
    return dict(status='provisional_interaction_pair',selected_indices=options[0]['indices'],
                cost_margin=margin,options=options,physical_pair_verified=False,force_two=False)


def guard_ownership(measurements,people,whole,order,scale):
    """Withhold conflicting leg hypotheses; do not invent or reassign hidden joints."""
    records=[]
    for m in measurements:
        r=dict(m,ownership_guard_passed=False,ownership_guard_reason='upstream_chain_unavailable')
        if m['usable']:
            target=int(m['target_candidate_track'][-1]);slot=order[target];rival=order[1-target]
            wx,wv=points(whole[slot],133);bx,bv=points(people[slot],17);ox,ov=points(people[rival],17)
            hip,knee,ankle,_,_,_=SIDES[m['side_unverified']]
            other_hips=[k for k in (11,12) if ov[k]]
            own=float(np.linalg.norm(wx[hip]-bx[hip]))
            rival_distance=min((float(np.linalg.norm(wx[hip]-ox[k])) for k in other_hips),default=None)
            r.update(ownership_guard_reason='ambiguous_hip_owner',own_hip_distance_px=own,rival_hip_distance_px=rival_distance)
            if rival_distance is not None and rival_distance-own>=8.:
                r.update(ownership_guard_passed=True,ownership_guard_reason='hip_anchor_supported_not_verified',
                         projected_chain_xy=wx[[hip,knee,ankle]].tolist())
        records.append(r)
    radius=max(4.,.05*scale);conflicts=[]
    for i,j in combinations(range(len(records)),2):
        a,b=records[i],records[j]
        if not a.get('projected_chain_xy') or not b.get('projected_chain_xy'):continue
        # Every leg is a separate slot: shared named joints remain ambiguous.
        distances=np.linalg.norm(np.asarray(a['projected_chain_xy'])-b['projected_chain_xy'],axis=1)
        if np.any(distances<=radius):
            conflicts.append(dict(slots=[i,j],same_named_distances_px=distances.tolist(),radius_px=radius))
    for conflict in conflicts:
        for i in conflict['slots']:
            records[i].update(ownership_guard_passed=False,ownership_guard_reason='shared_joint_ownership_conflict')
    for r in records:
        r['pre_guard_chain_usable']=r['usable']
        r['usable']=r['ownership_guard_passed']
        if not r['ownership_guard_passed']:
            r.update(projected_knee_interior_deg=None,projected_shank_foot_axis_deg=None,heel_xy=None)
        r['physical_owner_verified']=False
    return dict(measurements=records,conflicts=conflicts,correctness=None,
                policy='withhold_conflicts_without_reassigning_or_imputing')
