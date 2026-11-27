"""Model-anchor-only ownership proposals; never change a lower coordinate."""
from copy import deepcopy
from collections import Counter
import numpy as np

SETTINGS=dict(upper_response_floor=.3,whole_max_normalized_distance=.75,
    hip_max_normalized_distance=.5,minimum_normalized_margin=.15,
    minimum_torso_scale_px=20.,whole_minimum_common_anchors=3,
    coordinate_changes=False,auxiliary_owner_assignment=False,training_steps=0)
METHODS=('input_slot','whole_supported','whole_selective','hip_selective')
UPPER=(5,6,11,12)
CHAIN={13:11,15:11,14:12,16:12}


def anchors(person):
    xy=np.asarray(person['xy'],float);score=np.asarray(person['scores'],float)
    if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<17 or score.shape!=(len(xy),):
        raise ValueError('Body keypoint contract')
    return {j:xy[j] for j in UPPER if np.isfinite(xy[j]).all() and np.isfinite(score[j])
            and score[j]>=SETTINGS['upper_response_floor'] and
            0<=xy[j,0]<640 and 0<=xy[j,1]<360}


def shared_scale(inputs):
    lengths=[float(np.linalg.norm(p[s]-p[h])) for p in inputs for s,h in ((5,11),(6,12))
             if s in p and h in p]
    valid=[x for x in lengths if x>=SETTINGS['minimum_torso_scale_px']]
    return float(np.median(valid)) if valid else None


def whole_assignment(inputs,outputs,scale):
    costs=np.full((2,2),np.inf)
    if scale is not None:
        for i,p in enumerate(outputs):
            for j,q in enumerate(inputs):
                common=set(p)&set(q)
                if (len(common)>=SETTINGS['whole_minimum_common_anchors'] and
                    common&{5,6} and common&{11,12}):
                    costs[i,j]=np.mean([np.linalg.norm(p[k]-q[k]) for k in sorted(common)])/scale
    serial=[[float(x) if np.isfinite(x) else None for x in row] for row in costs]
    if not np.isfinite(costs).all():return dict(mapping=None,status='missing_anchors',costs=serial)
    orders=((0,1),(1,0));order=min(orders,key=lambda p:sum(costs[i,p[i]] for i in (0,1)))
    margin=SETTINGS['minimum_normalized_margin']
    supported=all(costs[i,j]<=SETTINGS['whole_max_normalized_distance'] and
                  costs[i,1-j]-costs[i,j]>=margin and costs[1-i,j]-costs[i,j]>=margin
                  for i,j in enumerate(order))
    return dict(mapping=list(order) if supported else None,
                status='supported_swap' if supported and order==(1,0) else
                       'supported_same' if supported else 'ambiguous_or_distant',costs=serial)


def hip_assignment(inputs,outputs,scale):
    choices={};records=[]
    for i,p in enumerate(outputs):
        for hip in (11,12):
            distances=[]
            for q in inputs:
                distances.append(min((float(np.linalg.norm(p[hip]-q[k]))/scale for k in (11,12)
                                      if hip in p and k in q and scale is not None),default=np.inf))
            winner=int(np.argmin(distances));margin=distances[1-winner]-distances[winner]
            accepted=(np.isfinite(distances).all() and
                      distances[winner]<=SETTINGS['hip_max_normalized_distance'] and
                      margin>=SETTINGS['minimum_normalized_margin'])
            choices[(i,hip)]=winner if accepted else None
            records.append(dict(input_slot=i,hip=hip,proposed_slot=choices[(i,hip)],
                status='supported' if accepted else 'missing_ambiguous_or_distant',
                costs=[float(d) if np.isfinite(d) else None for d in distances]))
    # More than two chains for one person cannot represent its two anatomical legs.
    counts=Counter(x for x in choices.values() if x is not None)
    for r in records:
        if r['proposed_slot'] is not None and counts[r['proposed_slot']]>2:
            choices[(r['input_slot'],r['hip'])]=None;r['status']='owner_chain_capacity_conflict';r['proposed_slot']=None
    return choices,records


def reassociate(people,wholebody,primary,auxiliary):
    if len(people)!=len(wholebody) or len(people) not in (0,2):raise ValueError('Selected pair contract')
    if primary and auxiliary:raise ValueError('Do not merge a pair with a singleton')
    if primary and not people:raise ValueError('Primary without input pair')
    if auxiliary and any(p.get('owner') is not None or p.get('identity_verified') or isinstance(p['slot'],int)
                         for p in auxiliary):raise ValueError('Auxiliary ownership must stay unknown')
    for p in primary:
        if p['slot'] not in (0,1) or p['joint'] not in CHAIN:raise ValueError('Primary lower contract')
    inputs=[anchors(p) for p in people];outputs=[anchors(p) for p in wholebody]
    scale=shared_scale(inputs)
    if people:
        whole=whole_assignment(inputs,outputs,scale);hip,records=hip_assignment(inputs,outputs,scale)
    else:whole=dict(mapping=None,status='no_pair',costs=None);hip={};records=[]
    methods={}
    for method in METHODS:
        pred=deepcopy(primary)
        for p in pred:
            slot=p['slot'];p['input_slot']=slot;p['identity_verified']=False;p['measurement_eligible']=False
            p['ownership_basis']='input_crop_slot'
            if method.startswith('whole'):
                if whole['mapping'] is not None:
                    p['slot']=whole['mapping'][slot];p['ownership_basis']='current_output_upper_proposal'
                elif method=='whole_selective':p['slot']=None;p['ownership_basis']='withheld_upper_ambiguity'
            elif method=='hip_selective':
                p['slot']=hip.get((slot,CHAIN[p['joint']]));p['ownership_basis']='current_output_hip_proposal'
        methods[method]=pred+deepcopy(auxiliary)
    return dict(methods=methods,whole=whole,hip=records,torso_scale_px=scale,
                no_coordinate_changes=True,auxiliary_verified_owners=0)
