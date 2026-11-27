"""Frozen single-review development evaluation; no fitting or label correction."""
from itertools import permutations
import numpy as np
from scipy.optimize import linear_sum_assignment

SETTINGS=dict(primary_hit_px=10.,secondary_hit_px=20.,owner_anchor_limit_px=60.,
    owner_anchor_sensitivity_px=[40.,60.,80.],owner_margin_px=12.,upper_score_floor=.3,
    lower_policy='finite in-image positive-response coordinate diagnostic; no calibrated visibility threshold',
    primary_reference='both human torso anchors visible; no model-dependent GT exclusions',
    missing_predictions='zero hits, retained in reference denominator',
    mode_gate='same original argmax coordinates, retain single_region only; no coordinate refinement',
    independent_test=False,training_steps=0,production_alerts=0)
METHODS=('rtmo_selected','rtmw_selected','prenet_raw','coam_raw','prenet_mode_gate','coam_mode_gate')
LOWER={13:'knee',14:'knee',15:'ankle',16:'ankle'}


def reference(frame):
    anchors={};points=[]
    for owner,p in frame['athletes'].items():
        if p['points']['torso']['state']=='visible':anchors[owner]=p['points']['torso']['xy']
        for j,v in p['points'].items():
            if j!='torso' and v['state']=='visible':points.append(dict(owner=owner,kind=j.split('_')[0],xy=v['xy'],annotation_slot=j))
    return dict(anchors=anchors,points=points,owner_reference_eligible=set(anchors)=={'A','B'})


def torso(person):
    xy=np.asarray(person['xy'],float);s=np.asarray(person['scores'],float)
    if xy.shape!=(17,2) or s.shape!=(17,) or not np.isfinite(xy).all() or not np.isfinite(s).all():raise ValueError('COCO17 pose required')
    valid=(s>=SETTINGS['upper_score_floor'])&(xy[:,0]>=0)&(xy[:,0]<640)&(xy[:,1]>=0)&(xy[:,1]<360)
    shoulders=[j for j in (5,6) if valid[j]];hips=[j for j in (11,12) if valid[j]]
    if not shoulders or not hips:return None
    return ((xy[shoulders].mean(0)+xy[hips].mean(0))*.5).tolist()


def owner_map(people,anchors,limit=60.):
    empty=dict(mapping=None,status='unavailable',costs=None,model_anchors=[])
    if len(people)!=2 or set(anchors)!={'A','B'}:return empty
    source=[torso(p) for p in people]
    if any(x is None for x in source):return dict(empty,status='missing_model_upper_anchors',model_anchors=source)
    cost=np.linalg.norm(np.asarray(source)[:,None,:]-np.asarray([anchors['A'],anchors['B']])[None,:,:],axis=2)
    choices=[(float(sum(cost[i,p[i]] for i in (0,1))),p) for p in ((0,1),(1,0))];choices.sort()
    order=choices[0][1]
    for slot,owner in enumerate(order):
        if (cost[slot,owner]>limit or cost[slot,1-owner]-cost[slot,owner]<SETTINGS['owner_margin_px'] or
            cost[1-slot,owner]-cost[slot,owner]<SETTINGS['owner_margin_px']):
            return dict(empty,status='ambiguous_or_distant',costs=cost.tolist(),model_anchors=source)
    return dict(mapping={i:'AB'[j] for i,j in enumerate(order)},status='matched_input_slots',
                costs=cost.tolist(),model_anchors=source)


def candidates(people):
    result=[]
    if len(people) not in (0,2):raise ValueError('Preserved selected pair or no pair')
    for slot,person in enumerate(people):
        xy=np.asarray(person['xy'],float);s=np.asarray(person['scores'],float)
        if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<17 or s.shape!=(len(xy),):raise ValueError('Body/wholebody contract')
        for j,kind in LOWER.items():
            loc=xy[j]
            if np.isfinite(loc).all() and np.isfinite(s[j]) and s[j]>0 and 0<=loc[0]<640 and 0<=loc[1]<360:
                result.append(dict(slot=slot,joint=j,kind=kind,xy=loc.tolist(),raw_response=float(s[j])))
    return result


def conditional(prediction):
    return candidates([dict(xy=x,scores=s) for x,s in zip(prediction['xy'],prediction['heatmap_peak'])])


def gated(raw,diagnostic):
    keep={(d['slot'],d['joint']) for d in diagnostic if d['status']=='single_region' and d['selected_image_xy'] is not None}
    return [dict(p) for p in raw if (p['slot'],p['joint']) in keep]


def hit_matching(gt,pred,radius):
    if radius<=0 or not np.isfinite(radius):raise ValueError('Positive finite radius required')
    if not gt or not pred:return []
    distance=np.linalg.norm(np.array([g['xy'] for g in gt])[:,None,:]-np.array([p['xy'] for p in pred])[None,:,:],axis=2)
    # Dummy columns allow no match; a valid match beats all possible distance tie costs.
    cost=np.zeros((len(gt),len(pred)+len(gt)))
    cost[:,:len(pred)]=np.where(distance<=radius,distance/(radius+1)-(len(gt)+1),1.)
    rows,cols=linear_sum_assignment(cost)
    return [dict(reference=int(a),prediction=int(b),distance_px=float(distance[a,b]))
            for a,b in zip(rows,cols) if b<len(pred) and distance[a,b]<=radius]


def evaluate(ref,pred,mapping,radius,with_owner):
    matches=[];groups=[(o,k) for o in ('A','B') for k in ('knee','ankle')] if with_owner else [(None,k) for k in ('knee','ankle')]
    for owner,kind in groups:
        gt=[(i,g) for i,g in enumerate(ref) if g['kind']==kind and (owner is None or g['owner']==owner)]
        pp=[(i,p) for i,p in enumerate(pred) if p['kind']==kind and
            (owner is None or (mapping is not None and mapping.get(p['slot'])==owner))]
        for m in hit_matching([g for _,g in gt],[p for _,p in pp],radius):
            matches.append(dict(reference=gt[m['reference']][0],prediction=pp[m['prediction']][0],distance_px=m['distance_px']))
    return dict(reference_points=len(ref),hits=len(matches),matches=matches,
                owner_mapping_unavailable=with_owner and mapping is None)
