"""Current predicted pelvis-leg hypotheses; no observed anatomy or injury claim."""
import copy
from itertools import product

import numpy as np

from joint_shank_decoder import SLOTS,validate,same_shank,to_image,solve
from shank_quality import (peak_list,sample_feature,cosine,probability,
    QUALITY_NAMES,TORSO_NAMES)

HIP_NAMES=('hip_score','hip_relative_peak','hip_contrast','hip_own_cos',
    'hip_rival_cos','hip_own_distance','hip_rival_distance')
EDGE_NAMES=tuple(f'{edge}_{stat}' for edge in ('upper_hip','hip_knee','knee_ankle')
    for stat in ('length','endpoint_cos','path_own_mean','path_rival_mean',
        'path_contrast_mean','path_contrast_min','path_continuity'))
NODE_NAMES=QUALITY_NAMES+TORSO_NAMES+HIP_NAMES
FEATURE_NAMES=NODE_NAMES+EDGE_NAMES
ARMS=('old_torso','hip_nodes','chain_edges','chain_graph')
SETTINGS=dict(candidate_floor=.05,hip_peaks=3,shanks_per_slot=6,triplets_per_slot=18,
    minimum_thigh_length=1.,path_samples=7,weak_radius=4.,
    conflict_radius=1.5,shank_margin=.05,hip_margin=.05,
    causal_current_frame=True,identity_verified=False,measurement_eligible=False,
    exact_global_hip_assignment=False,automatic_deployment=False)


def contexts(feature,prompts):
    f=np.asarray(feature,float);maps=np.asarray(prompts,float)
    if f.shape!=(1,384,16,12) or maps.shape!=(2,2,16,12) or not np.isfinite(f).all() or not np.isfinite(maps).all() or (maps<0).any() or not np.array_equal(maps[0],maps[1,::-1]):
        raise ValueError('Finite paired frozen feature context required')
    maps=maps[0];mass=maps.sum((1,2))
    if (mass<=0).any():raise ValueError('Missing upper maps')
    upper=np.einsum('phw,chw->pc',maps,f[0])/mass[:,None]
    yy,xx=np.mgrid[:16,:12];grid=np.stack((xx/11,yy/15),0)
    centers=np.einsum('phw,chw->pc',maps,grid)/mass[:,None]
    return f[0],upper,centers


def edge_features(f,start,end,upper,person):
    points=np.linspace(np.asarray(start,float),np.asarray(end,float),SETTINGS['path_samples'])
    features=[sample_feature(f,p) for p in points]
    own=np.array([cosine(v,upper[person]) for v in features])
    rival=np.array([cosine(v,upper[1-person]) for v in features])
    return [float(np.linalg.norm((np.asarray(start)-end)/[47,63])),
        cosine(features[0],features[-1]),float(own.mean()),float(rival.mean()),
        float((own-rival).mean()),float((own-rival).min()),
        float(np.mean([cosine(a,b) for a,b in zip(features[:-1],features[1:])]))]


def extend(pools,base_rows,heatmaps,feature,prompts,metadata=None,activation=None,image_size=None):
    h=validate(heatmaps);f,upper,centers=contexts(feature,prompts)
    base=np.asarray(base_rows,float).reshape(-1,23)
    if len(pools)!=4 or any(len(p)>6 for p in pools) or len(base)!=sum(map(len,pools)) or not np.isfinite(base).all():
        raise ValueError('Expected bounded original shanks and aligned features')
    triplets=[];rows=[];refs=[];cursor=0
    for slot,pool in enumerate(pools):
        person,side,knee,ankle=SLOTS[slot];hip=11 if side=='left' else 12
        hips=peak_list(h[person,hip]);retained=[]
        for shank_index,c in enumerate(pool):
            for peak in hips:
                point=peak['xy']
                if np.linalg.norm(np.asarray(point)-c['xy'][0])<1:continue
                if image_size is not None:
                    xy=np.asarray(to_image([point,point],metadata,activation))[0];w,height=image_size
                    if not 0<=xy[0]<w or not 0<=xy[1]<height:continue
                candidate=copy.deepcopy(c)
                candidate.update(proposed_hip=point,hip_joint=hip,hip_score=peak['score'],
                    shank_index=shank_index,upper_reference=(centers[person]*[47,63]).tolist(),
                    source='same_current_conditioned_joint_peaks')
                x,y=point;rival=max(0.,float(max(h[1-person,j,y,x] for j in (11,12))))
                score=peak['score'];contrast=(score-rival)/(score+rival+1e-6);v=sample_feature(f,point)
                node=[score,score/max(float(h[person,hip].max()),1e-12),contrast,
                    cosine(v,upper[person]),cosine(v,upper[1-person]),
                    *[float(np.linalg.norm(np.asarray(point)/[47,63]-centers[q])) for q in (person,1-person)]]
                edges=[]
                for start,end in ((candidate['upper_reference'],point),(point,c['xy'][0]),(c['xy'][0],c['xy'][1])):
                    edges+=edge_features(f,start,end,upper,person)
                refs.append([slot,len(retained)]);retained.append(candidate)
                rows.append([*base[cursor+shank_index],*node,*edges])
        cursor+=len(pool);triplets.append(retained)
    array=np.asarray(rows,float).reshape(-1,len(FEATURE_NAMES))
    if not np.isfinite(array).all():raise ValueError('Nonfinite chain features')
    return triplets,array,refs


def weak_chain_labels(pools,targets,weights):
    t=np.asarray(targets);w=np.asarray(weights)
    if t.shape!=(2,23,64,48) or w.shape!=(2,23) or not np.isfinite(t).all() or not np.isin(w,[0,1]).all():
        raise ValueError('Unchanged finite weak targets required')
    idx=t.reshape(2,23,-1).argmax(-1);xy=np.stack((idx%48,idx//48),-1);labels=[]
    for pool in pools:
        for c in pool:
            p=c['person'];j=[c['hip_joint'],*c['joints']]
            points=[c['proposed_hip'],*c['xy']]
            labels.append(int((np.linalg.norm(np.asarray(points)-xy[p,j],axis=1)<=4).all()) if w[p,j].all() else -1)
    return np.asarray(labels,int)


def ceiling(pools,targets,weights):
    t=np.asarray(targets);w=np.asarray(weights)
    if t.shape!=(2,23,64,48) or w.shape!=(2,23) or not np.isfinite(t).all() or not np.isin(w,[0,1]).all():raise ValueError('Invalid weak ceiling labels')
    idx=t.reshape(2,23,-1).argmax(-1);xy=np.stack((idx%48,idx//48),-1)
    known=available=0
    for slot,pool in enumerate(pools):
        p,side,k,a=SLOTS[slot];hip=11 if side=='left' else 12
        if not w[p,[hip,k,a]].all():continue
        known+=1
        available+=int(any((np.linalg.norm(np.array([c['proposed_hip'],*c['xy']])-xy[p,[hip,k,a]],axis=1)<=4).all() for c in pool))
    return dict(known_weak_full_chains=known,accessible_weak_full_chains=available)


def marginalize(pools,scores,threshold):
    if len(pools)!=4 or any(len(p)>18 for p in pools) or len(scores)!=sum(map(len,pools)) or not np.isfinite(scores).all() or not 0<=threshold<=1:
        raise ValueError('Invalid bounded chain scores')
    grouped=[];cursor=0
    for pool in pools:
        choices={}
        for c in pool:
            value=float(scores[cursor]);cursor+=1
            choices.setdefault(c['shank_index'],[]).append((value,c))
        selected=[]
        for index,options in sorted(choices.items()):
            options.sort(key=lambda q:(-q[0],q[1]['proposed_hip']))
            value,c=options[0];candidate=copy.deepcopy(c)
            different=[s for s,q in options[1:] if np.linalg.norm(np.array(q['proposed_hip'])-c['proposed_hip'])>1.5]
            # NULL is a competing hip hypothesis, even if only one raw hip survived.
            margin=value-max([threshold,*different])
            candidate.update(weak_chain_score=value,quality=value-threshold,hip_margin=float(margin),
                hip_ambiguous=bool(margin<SETTINGS['hip_margin']-1e-9))
            selected.append(candidate)
        if len(selected)>6:raise ValueError('Too many distinct shanks')
        grouped.append(selected)
    return grouped


def conflict(a,b):
    if a is None or b is None:return False
    if same_shank(a,b):return True
    if a.get('hip_ambiguous') or b.get('hip_ambiguous'):return False
    # Shared thigh hypotheses compete even when they predict different ankle endpoints.
    return bool(np.linalg.norm(np.array(a['proposed_hip'])-b['proposed_hip'])<=1.5
        and np.linalg.norm(np.array(a['xy'][0])-b['xy'][0])<=1.5)


def graph_solve(pools):
    if len(pools)!=4 or any(len(p)>6 for p in pools):raise ValueError('Invalid graph bounds')
    choices=[[None,*p] for p in pools];states=[];values=[]
    for state in product(*(range(len(p)) for p in choices)):
        selected=[choices[i][j] for i,j in enumerate(state)]
        if any(conflict(a,b) for i,a in enumerate(selected) for b in selected[:i]):continue
        states.append(state);values.append(sum(c['quality'] for c in selected if c is not None))
    states=np.asarray(states,int);values=np.asarray(values,float);best=int(values.argmax());total=float(values[best]);decisions=[]
    for slot,index in enumerate(states[best]):
        chosen=choices[slot][index]
        different=np.array([not same_shank(chosen,choices[slot][j]) for j in states[:,slot]])
        margin=total-float(values[different].max()) if different.any() else None
        accept=chosen is not None and margin is not None and margin>=.05-1e-9
        decisions.append(dict(slot=slot,person=SLOTS[slot][0],side=SLOTS[slot][1],selected_index=int(index),
            candidate=copy.deepcopy(chosen),xy=copy.deepcopy(chosen['xy']) if accept else None,
            margin=margin,reason='accepted_unverified' if accept else 'null' if chosen is None else 'ambiguous',
            hip=None,identity_verified=False,measurement_eligible=False,risk_warning=None))
    return dict(arm='chain_graph',total_reward=total,state_count=len(states),decisions=decisions,
        accepted=sum(d['xy'] is not None for d in decisions),accuracy=None)


def decode(pools,rows,refs,models):
    array=np.asarray(rows,float).reshape(-1,len(FEATURE_NAMES))
    expected=[[s,i] for s,pool in enumerate(pools) for i in range(len(pool))]
    if refs!=expected or len(array)!=len(refs):raise ValueError('Triplet order changed')
    out={}
    for arm in ('hip_nodes','chain_edges'):
        scored=marginalize(pools,probability(models[arm],array),models[arm]['threshold'])
        out[arm]=solve(scored,'exclusive');out[arm]['arm']=arm
        if arm=='chain_edges':out['chain_graph']=graph_solve(scored)
    for result in out.values():
        for d in result['decisions']:
            c=d['candidate'];d['proposed_hip']=copy.deepcopy(c['proposed_hip']) if d['xy'] is not None and not c['hip_ambiguous'] else None
            d['hip_observed']=False
    return out


def chain_counts(result,targets,weights):
    t=np.asarray(targets);w=np.asarray(weights);idx=t.reshape(2,23,-1).argmax(-1);xy=np.stack((idx%48,idx//48),-1)
    known=emitted=near=0
    for d,(p,side,k,a) in zip(result['decisions'],SLOTS):
        hip=11 if side=='left' else 12
        if not w[p,[hip,k,a]].all():continue
        known+=1
        if d['xy'] is None or d.get('proposed_hip') is None:continue
        emitted+=1
        near+=int((np.linalg.norm(np.asarray([d['proposed_hip'],*d['xy']])-xy[p,[hip,k,a]],axis=1)<=4).all())
    return dict(known_weak_full_chains=known,emitted_proposed_full_chains=emitted,within4_full_chain_miss_inclusive=near)
