"""Masked, unordered two-body geometry. No athlete IDs or measured joint torque."""
import numpy as np
from upper_duplicate_v1 import suppress, upper

PAIRS = (((9,10),(15,16)), ((7,8),(15,16)), ((9,10),(13,14)),
         ((13,14),(13,14)), ((15,16),(15,16)))
ANCHOR_NAMES = ['torso_center_distance']
for group in ('wrist_ankle','elbow_ankle','wrist_knee','knee_knee','ankle_ankle'):
    ANCHOR_NAMES += [group+'_minimum',group+'_median',group+'_observed_fraction']
for group in ('projected_knee_angle','projected_elbow_angle'):
    ANCHOR_NAMES += [group+'_minimum',group+'_mean',group+'_maximum',group+'_observed_fraction']
ANCHOR_NAMES += ['absolute_torso_axis_cosine']
NAMES = [name+'_'+stat for stat in ('mean','span','endpoint_change','anchor_fraction') for name in ANCHOR_NAMES]+['pair_anchor_fraction']
QUALITY_COLUMNS = [i for i,name in enumerate(NAMES) if 'observed_fraction' in name or name.endswith('anchor_fraction')]
METHOD = dict(schema='heel-interaction-proxies-v67', anchors=[0,8,15], joint_score=.5,
    exactly_two_after_existing_suppression=True, torso='at least one shoulder and hip per candidate; projected axis length 16..320px',
    distances='cross-candidate Euclidean distance / mean projected torso length, clipped at 6; minimum/median/count',
    angles='projected 2D bend / 180; NOT anatomical 3D knee angle, inversion, axial rotation or torque',
    invariance='unordered candidate exchange and global reflection/translation; scale invariance inside fixed image/gates',
    temporal='masked mean/span of unordered summaries; endpoint change only when both endpoints observed; NOT named-joint velocity',
    minimum_pair_anchors=2, anchor_dimensions=25, dimensions=101,
    missing='zero numeric placeholder plus explicit observation masks; no interpolation; unavailable windows have exact teacher logits',
    feature_extraction_labels=False, physical_owner_verified=False, athlete_ids=False, temporal_tracking=False,
    injury_probability=None, offline_future_context=True, new_pose_inference=0)


def angle(a,b,c):
    u=a-b; v=c-b; den=np.linalg.norm(u)*np.linalg.norm(v)
    if den < 1e-6: return None
    return float(np.arccos(np.clip(np.dot(u,v)/den,-1,1))/np.pi)


def anchor(people):
    people=suppress(people)['candidates']
    values=np.zeros(25,np.float32); observed=np.zeros(25,bool)
    if len(people)!=2: return values,observed,False
    prepared=[]; centers=[]; axes=[]; lengths=[]
    for p in people:
        xy,valid=upper(p); valid &= np.asarray(p['scores'])>=.5
        shoulders=[i for i in (5,6) if valid[i]]; hips=[i for i in (11,12) if valid[i]]
        if not shoulders or not hips: return values,observed,False
        shoulder=xy[shoulders].mean(0); hip=xy[hips].mean(0); axis=hip-shoulder
        length=float(np.linalg.norm(axis))
        if not 16.<=length<=320.: return values,observed,False
        prepared.append((xy,valid)); centers.append((shoulder+hip)/2); axes.append(axis/length); lengths.append(length)
    scale=float(np.mean(lengths)); values[0]=min(6.,np.linalg.norm(centers[0]-centers[1])/scale); observed[0]=True
    at=1
    for first,second in PAIRS:
        distances=[]
        for a,b in ((0,1),(1,0)):
            xy,ok=prepared[a]; other,valid=prepared[b]
            for i in first:
                for j in second:
                    if ok[i] and valid[j]: distances.append(min(6.,float(np.linalg.norm(xy[i]-other[j])/scale)))
        if distances:
            values[at:at+2]=[min(distances),float(np.median(distances))]; observed[at:at+2]=True
        values[at+2]=len(distances)/8.; observed[at+2]=True; at+=3
    for chains in (((11,13,15),(12,14,16)),((5,7,9),(6,8,10))):
        angles=[]
        for xy,valid in prepared:
            for chain in chains:
                if valid[list(chain)].all():
                    value=angle(*xy[list(chain)])
                    if value is not None: angles.append(value)
        if angles:
            values[at:at+3]=[min(angles),float(np.mean(angles)),max(angles)]; observed[at:at+3]=True
        values[at+3]=len(angles)/4.; observed[at+3]=True; at+=4
    values[at]=abs(float(np.dot(axes[0],axes[1]))); observed[at]=True
    return values,observed,True


def window(people_by_anchor):
    if len(people_by_anchor)!=3: raise ValueError('Three anchors required')
    rows=[anchor(p) for p in people_by_anchor]; x=np.stack([r[0] for r in rows]); m=np.stack([r[1] for r in rows])
    available=sum(r[2] for r in rows)>=2
    result=np.zeros(101,np.float32); mask=np.zeros(101,bool)
    if not available: return result,mask,False
    for j in range(25):
        vals=x[m[:,j],j]
        if len(vals): result[j]=vals.mean(); mask[j]=True
        if len(vals)>=2: result[25+j]=np.ptp(vals); mask[25+j]=True
        if m[0,j] and m[2,j]: result[50+j]=x[2,j]-x[0,j]; mask[50+j]=True
        result[75+j]=m[:,j].sum()/3.; mask[75+j]=True
    result[100]=sum(r[2] for r in rows)/3.; mask[100]=True
    return result,mask,True


def standardize_fit(x,observed,available):
    x,observed,available=validate(x,observed,available)
    mean=np.zeros(101,np.float32); scale=np.ones(101,np.float32)
    for j in range(101):
        values=x[observed[:,j]&available,j].astype(np.float64)
        if len(values)>=2: mean[j]=values.mean(); scale[j]=max(.1,float(values.std()))
    return mean,scale


def validate(x,observed,available):
    x=np.asarray(x,np.float32); observed=np.asarray(observed); available=np.asarray(available)
    if x.ndim!=2 or x.shape[1]!=101 or observed.shape!=x.shape or observed.dtype!=bool or available.shape!=(len(x),) or available.dtype!=bool or not np.isfinite(x).all():
        raise ValueError('Finite 101D masked features required')
    if observed[~available].any() or (x[~observed]!=0).any(): raise ValueError('Unobserved values must be zero placeholders')
    return x,observed,available


def transform(x,observed,available,mean,scale,mode):
    x,observed,available=validate(x,observed,available)
    mean=np.asarray(mean,np.float32); scale=np.asarray(scale,np.float32)
    if mean.shape!=(101,) or scale.shape!=(101,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale<.1).any() or mode not in ('quality_only','interaction'):
        raise ValueError('Training-only normalization and explicit mode required')
    z=np.zeros_like(x); use=observed.copy()
    if mode=='quality_only':
        keep=np.zeros(101,bool); keep[QUALITY_COLUMNS]=True; use &= keep[None,:]
    z[use]=np.clip(((x-mean)/scale)[use],-5,5)
    result=np.concatenate((z,observed.astype(np.float32),available[:,None].astype(np.float32)),axis=1)
    result[~available]=0
    return result
