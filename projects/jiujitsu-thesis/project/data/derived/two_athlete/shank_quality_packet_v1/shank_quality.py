"""Weak candidate rescoring, not calibrated anatomical or injury confidence."""
from itertools import product
import copy

import cv2
import numpy as np

from joint_shank_decoder import SLOTS, validate, solve, to_image

SETTINGS = dict(candidate_floor=.05, peaks_per_joint=3, nms_radius=3,
    candidates_per_slot=6, min_length=1., weak_radius=4., seed=1003,
    logistic_C=1., max_iter=1000, threshold_grid=[.2,.3,.4,.5,.6,.7,.8,.9],
    weak_precision_target=.8, minimum_oof_support=12, ambiguity_margin=.05,
    independent_validation=False, automatic_deployment=False)
QUALITY_NAMES = ('k_score','a_score','min_score','mean_score','k_relative_peak',
    'a_relative_peak','k_entropy','a_entropy','k_local_mass','a_local_mass',
    'own_rival_contrast','length')
TORSO_NAMES = ('k_own_cos','k_rival_cos','a_own_cos','a_rival_cos',
    'k_cos_difference','a_cos_difference','k_a_cos','k_own_distance',
    'k_rival_distance','a_own_distance','a_rival_distance')
ARMS = ('floor_only','quality_score','torso_score')


def peak_list(array):
    maximum=cv2.dilate(np.asarray(array,np.float32),np.ones((3,3),np.uint8))
    ys,xs=np.where((array>=maximum)&(array>=SETTINGS['candidate_floor']))
    order=sorted(zip(xs.tolist(),ys.tolist()),key=lambda p:(-float(array[p[1],p[0]]),p[1],p[0]))
    kept=[]
    for x,y in order:
        if all(np.linalg.norm(np.array([x,y])-q['xy'])>SETTINGS['nms_radius'] for q in kept):
            kept.append(dict(xy=[x,y],score=float(array[y,x])))
        if len(kept)==3:break
    return kept


def candidate_pools(heatmaps,metadata=None,activation=None,image_size=None):
    data=validate(heatmaps);pools=[]
    for person,side,knee,ankle in SLOTS:
        pool=[]
        for k,a in product(peak_list(data[person,knee]),peak_list(data[person,ankle])):
            xy=[k['xy'],a['xy']]
            if np.linalg.norm(np.asarray(xy[0])-xy[1])<1:continue
            scores=[k['score'],a['score']];rivals=[]
            for j,(x,y) in zip((knee,ankle),xy):
                channels=(13,14) if j in (13,14) else (15,16)
                rivals.append(max(0.,float(max(data[1-person,c,y,x] for c in channels))))
            contrast=float(np.mean((np.array(scores)-rivals)/(np.array(scores)+rivals+1e-6)))
            pool.append(dict(xy=xy,joints=[knee,ankle],person=person,side=side,
                scores=scores,rival_scores=rivals,quality=float(np.mean(scores))-.3,
                ownership_evidence=contrast,source='same_person_conditioned_heatmap'))
        pool.sort(key=lambda c:(-c['quality'],c['xy']));pool=pool[:6]
        if image_size is not None:
            w,h=image_size
            retained=[]
            for c in pool:
                xy=np.asarray(to_image(c['xy'],metadata,activation))
                if ((xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)).all():retained.append(c)
            pool=retained
        pools.append(pool)
    return pools


def cosine(a,b):
    return float(np.dot(a,b)/max(float(np.linalg.norm(a)*np.linalg.norm(b)),1e-12))


def sample_feature(feature,xy):
    x,y=np.asarray(xy,float)/[47,63]*[11,15]
    if not 0<=x<=11 or not 0<=y<=15:raise ValueError('Point outside feature map')
    x0,y0=int(x),int(y);x1,y1=min(11,x0+1),min(15,y0+1)
    dx,dy=x-x0,y-y0
    return ((1-dx)*(1-dy)*feature[:,y0,x0]+dx*(1-dy)*feature[:,y0,x1]
        +(1-dx)*dy*feature[:,y1,x0]+dx*dy*feature[:,y1,x1])


def features_for(pools,heatmaps,feature,prompts):
    data=validate(heatmaps);feature=np.asarray(feature,float);prompts=np.asarray(prompts,float)
    if feature.shape!=(1,384,16,12) or prompts.shape!=(2,2,16,12) or not np.isfinite(feature).all() or not np.isfinite(prompts).all():
        raise ValueError('Expected finite frozen features and paired upper maps')
    if (prompts<0).any() or not np.array_equal(prompts[0],prompts[1,::-1]):
        raise ValueError('Upper maps must swap with person conditioning')
    maps=prompts[0];mass=maps.sum((1,2))
    if (mass<=0).any():raise ValueError('Missing upper prompt')
    f=feature[0];upper=np.einsum('phw,chw->pc',maps,f)/mass[:,None]
    yy,xx=np.mgrid[:16,:12];grid=np.stack((xx/11,yy/15),0)
    centers=np.einsum('phw,chw->pc',maps,grid)/mass[:,None]
    stats={}
    for person,_,k,a in SLOTS:
        for j in (k,a):
            v=np.maximum(data[person,j],0).astype(float);prob=v/max(v.sum(),1e-12)
            entropy=float(-(prob*np.log(np.maximum(prob,1e-12))).sum()/np.log(v.size))
            stats[person,j]=(float(v.max()),entropy,prob)
    rows=[];refs=[]
    for slot,pool in enumerate(pools):
        for index,c in enumerate(pool):
            p=c['person'];points=c['xy'];s=c['scores'];values=[]
            relative=[];ent=[];local=[]
            for j,(x,y),score in zip(c['joints'],points,s):
                maximum,entropy,prob=stats[p,j]
                relative.append(score/max(maximum,1e-12));ent.append(entropy)
                local.append(float(prob[max(0,y-1):min(64,y+2),max(0,x-1):min(48,x+2)].sum()))
            values=[*s,min(s),float(np.mean(s)),*relative,*ent,*local,c['ownership_evidence'],
                float(np.linalg.norm((np.array(points[0])-points[1])/[47,63]))]
            kp,ap=[sample_feature(f,xy) for xy in points]
            co=[cosine(kp,upper[p]),cosine(kp,upper[1-p]),cosine(ap,upper[p]),cosine(ap,upper[1-p])]
            distance=[float(np.linalg.norm(np.asarray(xy)/[47,63]-centers[q])) for xy in points for q in (p,1-p)]
            values += [*co,co[0]-co[1],co[2]-co[3],cosine(kp,ap),*distance]
            rows.append(values);refs.append([slot,index])
    array=np.asarray(rows,float).reshape(-1,len(QUALITY_NAMES)+len(TORSO_NAMES))
    if not np.isfinite(array).all():raise ValueError('Nonfinite feature')
    return array,refs


def weak_labels(pools,targets,weights):
    target=np.asarray(targets);weight=np.asarray(weights)
    if target.shape!=(2,23,64,48) or weight.shape!=(2,23) or not np.isfinite(target).all() or not np.isin(weight,[0,1]).all():
        raise ValueError('Unchanged finite weak labels required')
    idx=target.reshape(2,23,-1).argmax(-1);ref=np.stack((idx%48,idx//48),-1)
    labels=[]
    for pool in pools:
        for c in pool:
            p=c['person'];j=c['joints']
            if not weight[p,j].all():labels.append(-1);continue
            d=np.linalg.norm(np.asarray(c['xy'])-ref[p,j],axis=1)
            labels.append(int((d<=SETTINGS['weak_radius']).all()))
    return np.asarray(labels,int)


def probability(model,rows):
    rows=np.asarray(rows,float);n=model['n_features']
    if rows.ndim!=2 or rows.shape[1]<n or not np.isfinite(rows).all():raise ValueError('Invalid feature rows')
    mean=np.asarray(model['mean'],float);scale=np.asarray(model['scale'],float);coef=np.asarray(model['coef'],float)
    if mean.shape!=(n,) or scale.shape!=(n,) or coef.shape!=(n,) or not np.isfinite([*mean,*scale,*coef,model['intercept']]).all() or (scale<=0).any():
        raise ValueError('Invalid safe JSON score model')
    z=((rows[:,:n]-mean)/scale)@coef+model['intercept']
    return 1/(1+np.exp(-np.clip(z,-40,40)))


def choose_threshold(labels,scores):
    y=np.asarray(labels);s=np.asarray(scores,float)
    if y.shape!=s.shape or not np.isin(y,[0,1]).all() or not np.isfinite(s).all() or ((s<0)|(s>1)).any():
        raise ValueError('Expected binary weak labels and score in [0,1]')
    table=[]
    for t in SETTINGS['threshold_grid']:
        selected=s>=t;support=int(selected.sum());tp=int(y[selected].sum())
        precision=tp/support if support else None
        table.append(dict(threshold=t,support=support,weak_true_positive=tp,weak_precision=precision))
    eligible=[r for r in table if r['support']>=SETTINGS['minimum_oof_support'] and r['weak_precision']>=SETTINGS['weak_precision_target']]
    best=max(eligible,key=lambda r:(r['weak_true_positive'],r['weak_precision'],r['threshold'])) if eligible else None
    return dict(threshold=best['threshold'] if best else 1.,table=table,
        fallback=best is None,scope='scorer-only image-crossfit on pose-training weak images; not independent')


def decode_scores(pools,rows,refs,models):
    result={};result['floor_only']=solve(pools,'ownership')
    if len(rows)!=len(refs) or len(refs)!=sum(map(len,pools)):raise ValueError('Wrong candidate row count')
    expected=[[s,i] for s,pool in enumerate(pools) for i in range(len(pool))]
    if refs!=expected:raise ValueError('Row ordering changed')
    for arm in ('quality_score','torso_score'):
        scored=copy.deepcopy(pools);prob=probability(models[arm],rows)
        for (slot,index),p in zip(refs,prob):
            c=scored[slot][index];c['weak_quality_score']=float(p)
            c['quality']=float(p)-models[arm]['threshold']
        # Learned contrast is already an input; do not add the hand-set ownership bonus.
        result[arm]=solve(scored,'exclusive')
    for arm in ARMS:result[arm]['arm']=arm
    return result
