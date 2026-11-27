"""Current-frame bounded joint shank assignment; predicted peaks are not observations."""
from itertools import product
import copy

import cv2
import numpy as np

SETTINGS=dict(min_peak_score=.3,peaks_per_joint=3,nms_radius=3,
    candidates_per_slot=6,conflict_radius=1.5,min_shank_length=1.,
    ambiguity_margin=.05,ownership_weight=.2,coordinates='integer_heatmap_peaks',
    identity_verified=False,measurement_eligible=False,future_frames=False)
SLOTS=((0,'left',13,15),(0,'right',14,16),(1,'left',13,15),(1,'right',14,16))
ARMS=('independent','exclusive','ownership')


def validate(heatmaps):
    data=np.asarray(heatmaps)
    if data.shape!=(2,23,64,48) or data.dtype.kind not in 'fi' or not np.isfinite(data).all():
        raise ValueError('Finite paired 23x64x48 heatmaps required')
    return data


def peaks(array):
    maximum=cv2.dilate(np.asarray(array,np.float32),np.ones((3,3),np.uint8))
    ys,xs=np.where((array>=maximum)&(array>=SETTINGS['min_peak_score']))
    order=sorted(zip(xs.tolist(),ys.tolist()),key=lambda p:(-float(array[p[1],p[0]]),p[1],p[0]))
    kept=[]
    for x,y in order:
        if all(np.hypot(x-q['xy'][0],y-q['xy'][1])>SETTINGS['nms_radius'] for q in kept):
            kept.append(dict(xy=[x,y],score=float(array[y,x])))
        if len(kept)==SETTINGS['peaks_per_joint']:break
    return kept


def options(heatmaps):
    data=validate(heatmaps);pools=[];counts=[]
    for person,side,knee,ankle in SLOTS:
        candidates=[]
        kp,ap=peaks(data[person,knee]),peaks(data[person,ankle])
        for k,a in product(kp,ap):
            xy=[k['xy'],a['xy']]
            if np.linalg.norm(np.asarray(xy[0])-xy[1])<SETTINGS['min_shank_length']:continue
            scores=[k['score'],a['score']];contrast=[];rivals=[]
            for j,p,own in zip((knee,ankle),xy,scores):
                channels=(13,14) if j in (13,14) else (15,16)
                rival=max(0.,float(max(data[1-person,c,p[1],p[0]] for c in channels)))
                rivals.append(rival);contrast.append((own-rival)/(own+rival+1e-6))
            quality=float(np.mean(scores))-SETTINGS['min_peak_score']
            candidates.append(dict(xy=xy,joints=[knee,ankle],person=person,side=side,
                scores=scores,rival_scores=rivals,quality=quality,
                ownership_evidence=float(np.mean(contrast)),source='same_person_conditioned_heatmap'))
        candidates.sort(key=lambda c:(-c['quality'],c['xy']))
        counts.append(dict(knee_peaks=len(kp),ankle_peaks=len(ap),valid_combinations=len(candidates),
            truncated=max(0,len(candidates)-SETTINGS['candidates_per_slot'])))
        pools.append(candidates[:SETTINGS['candidates_per_slot']])
    return pools,counts


def same_shank(a,b):
    if a is None or b is None:return a is b
    return bool(np.max(np.linalg.norm(np.asarray(a['xy'])-b['xy'],axis=1))<=SETTINGS['conflict_radius'])


def reward(candidate,arm):
    if candidate is None:return 0.
    return candidate['quality']+(SETTINGS['ownership_weight']*candidate['ownership_evidence'] if arm=='ownership' else 0.)


def solve(pools,arm):
    if arm not in ARMS or len(pools)!=4 or any(len(p)>6 for p in pools):raise ValueError('Invalid bounded assignment')
    choices=[[None,*p] for p in pools];states=[];values=[]
    for state in product(*(range(len(c)) for c in choices)):
        selected=[choices[s][n] for s,n in enumerate(state)]
        if arm!='independent' and any(selected[a] is not None and selected[b] is not None and same_shank(selected[a],selected[b])
            for a in range(4) for b in range(a)):continue
        states.append(state);values.append(sum(reward(c,arm) for c in selected))
    states=np.asarray(states,int);values=np.asarray(values,float)
    best=int(values.argmax());total=float(values[best]);decisions=[]
    for slot,index in enumerate(states[best]):
        chosen=choices[slot][index]
        different=np.array([not same_shank(chosen,choices[slot][j]) for j in states[:,slot]])
        margin=total-float(values[different].max()) if different.any() else None
        accept=chosen is not None and margin is not None and margin>=SETTINGS['ambiguity_margin']-1e-9
        decisions.append(dict(slot=slot,person=SLOTS[slot][0],side=SLOTS[slot][1],
            selected_index=int(index),candidate=copy.deepcopy(chosen),
            xy=copy.deepcopy(chosen['xy']) if accept else None,margin=margin,
            reason='accepted_unverified' if accept else ('null' if chosen is None else 'ambiguous'),
            identity_verified=False,measurement_eligible=False,hip=None,risk_warning=None))
    return dict(arm=arm,total_reward=total,state_count=len(states),decisions=decisions,
        accepted=sum(d['xy'] is not None for d in decisions),accuracy=None)


def decode(heatmaps):
    pools,counts=options(heatmaps)
    return dict(options=pools,pool_counts=counts,arms={arm:solve(pools,arm) for arm in ARMS})


def to_image(points,meta,activation_size=None):
    # This vendor codec scales by amap_size, not amap_size-1. No DARK refinement.
    xy=np.asarray(points,float)
    size=np.asarray(meta['input_size'],float);scale=np.asarray(meta['input_scale'],float);center=np.asarray(meta['input_center'],float)
    if xy.shape!=(2,2) or not np.isfinite(xy).all() or size.shape!=(2,) or scale.shape!=(2,) or center.shape!=(2,) or not np.isfinite([*size,*scale,*center]).all() or (size<=1).any() or (scale<=0).any():
        raise ValueError('Invalid points/crop metadata')
    activation=size if activation_size is None else np.asarray(activation_size,float)
    if activation.shape!=(2,) or not np.isfinite(activation).all() or (activation<=0).any():
        raise ValueError('Invalid pinned activation size')
    input_xy=xy/np.array([47,63])*activation+size/2-activation/2
    return (input_xy/size*scale+center-.5*scale).tolist()


def weak_counts(result,targets,weights):
    target=np.asarray(targets);weight=np.asarray(weights)
    if target.shape!=(2,23,64,48) or weight.shape!=(2,23) or not np.isfinite(target).all() or not np.isin(weight,[0,1]).all():
        raise ValueError('Expected unchanged weak heatmaps and binary weights')
    peaks_ref=target.reshape(2,23,-1).argmax(-1)
    ref=np.stack([peaks_ref%48,peaks_ref//48],-1)
    counts=dict(weak_points=0,emitted_weak_points=0,within4_including_withheld_as_miss=0,distances=[])
    for d,(_,_,knee,ankle) in zip(result['decisions'],SLOTS):
        for offset,j in enumerate((knee,ankle)):
            p=d['person']
            if not weight[p,j]:continue
            counts['weak_points']+=1
            if d['xy'] is not None:
                distance=float(np.linalg.norm(np.asarray(d['xy'][offset])-ref[p,j]))
                counts['emitted_weak_points']+=1;counts['distances'].append(distance)
                counts['within4_including_withheld_as_miss']+=int(distance<=4)
    return counts
