"""Short-prefix point tracks propose ownership, never anatomy or measurements."""
from copy import deepcopy
from collections import Counter
import cv2
import numpy as np
from lower_owner_reassociate_v18 import anchors,shared_scale,whole_assignment

LOWER={13:'knee',14:'knee',15:'ankle',16:'ankle'}
METHODS=('input_slot','lk_motion','lk_rgb','cotracker_rgb','cotracker_selective')
SETTINGS=dict(prefix_max_s=1.,seed_observations=3,max_frames=32,max_queries=48,
    seed_response_floor=.3,seed_agreement_px=12.,seed_rival_margin_px=8.,
    track_fb_max_px=1.5,lk_error_max=20.,native_gap_max_s=.15,
    gray_change_reset=40.,match_radius_px=12.,owner_cost_margin=.25,
    patch_radius_px=6,appearance_max=.35,cotracker_visibility_min=.9,
    cotracker_confidence_min=.6,measurement_eligible=False,training_steps=0,
    upper_bridge='unchanged v18 model-anchor assignment, no human anchors',
    future_frames=False,transported_coordinates_are_observations=False)


def patch(frame,xy):
    x,y=np.rint(xy).astype(int);r=SETTINGS['patch_radius_px'];h,w=frame.shape[:2]
    if not r<=x<w-r or not r<=y<h-r:return None
    hsv=cv2.cvtColor(frame[y-r:y+r+1,x-r:x+r+1],cv2.COLOR_BGR2HSV).astype(np.int32)
    bins=(hsv[:,:,0]*12//180)*16+(hsv[:,:,1]//64)*4+hsv[:,:,2]//64
    hist=np.bincount(bins.ravel(),minlength=192).astype(float)
    return np.sqrt(hist/hist.sum()).tolist()


def appearance(a,b):
    if a is None or b is None:return None
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b))/np.sqrt(2.))


def validate_queries(queries,frames):
    if len(queries)>SETTINGS['max_queries']:raise ValueError('Query budget')
    for q in queries:
        if type(q['start']) is not int or not 0<=q['start']<frames-1:raise ValueError('Only past queries allowed')
        if q['slot'] not in (0,1) or q['kind'] not in ('upper','knee','ankle'):raise ValueError('Query kind/slot')
        if not np.isfinite(q['xy']).all() or len(q['xy'])!=2:raise ValueError('Finite query coordinate')
        if not 0<=q['xy'][0]<640 or not 0<=q['xy'][1]<360:raise ValueError('In-frame query coordinate')


def seed_queries(pair,frame,offset):
    if len(pair['selected_people'])!=2 or pair['wholebody'] is None:return []
    queries=[];people=pair['selected_people'];whole=pair['wholebody']
    for slot,person in enumerate(people):
        for joint,xy in anchors(person).items():
            queries.append(dict(group=pair['task']['key'],start=offset,slot=slot,joint=joint,
                kind='upper',xy=xy.tolist(),descriptor=None,identity_verified=False))
        other=people[1-slot]
        for joint,kind in LOWER.items():
            xy=np.asarray(whole[slot]['xy'][joint],float);own=np.asarray(person['xy'][joint],float)
            score=[person['scores'][joint],whole[slot]['scores'][joint]]
            if (not np.isfinite(xy).all() or not np.isfinite(own).all() or not np.isfinite(score).all()
                or min(score)<SETTINGS['seed_response_floor'] or not 0<=xy[0]<640 or not 0<=xy[1]<360):continue
            distance=float(np.linalg.norm(xy-own))
            rivals=[float(np.linalg.norm(xy-np.asarray(other['xy'][j]))) for j,k in LOWER.items()
                    if k==kind and other['scores'][j]>=SETTINGS['seed_response_floor']
                    and np.isfinite(other['xy'][j]).all()]
            if (distance>SETTINGS['seed_agreement_px'] or not rivals or
                min(rivals)-distance<SETTINGS['seed_rival_margin_px']):continue
            desc=patch(frame,xy)
            if desc is None:continue
            queries.append(dict(group=pair['task']['key'],start=offset,slot=slot,joint=joint,kind=kind,
                xy=xy.tolist(),descriptor=desc,identity_verified=False,seed_anatomy_verified=False))
    return queries


def valid_sequence(frames,times):
    if len(frames)!=len(times) or len(frames)<2 or len(frames)>SETTINGS['max_frames']:raise ValueError('Prefix frame count')
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('Strictly increasing prefix time')
    if times[-1]-times[0]>SETTINGS['prefix_max_s']+1e-8:raise ValueError('Prefix too long')
    if any(f.shape!=(360,640,3) or f.dtype!=np.uint8 for f in frames):raise ValueError('BGR frame contract')
    gray=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames]
    if np.any(np.diff(times)>SETTINGS['native_gap_max_s']+1e-8):return gray,'native_gap'
    if any(np.abs(a.astype(float)-b).mean()>SETTINGS['gray_change_reset'] for a,b in zip(gray,gray[1:])):
        return gray,'gray_change_reset_not_verified_cut'
    return gray,'eligible_prefix'


def lk_tracks(frames,times,queries):
    validate_queries(queries,len(frames))
    gray,status=valid_sequence(frames,times);xy=np.asarray([q['xy'] for q in queries],np.float32).reshape(-1,2)
    valid=np.zeros(len(queries),bool);calls=0
    if status!='eligible_prefix':return dict(xy=xy.tolist(),valid=valid.tolist(),status=status,model_calls=0,lk_calls=0)
    params=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01),minEigThreshold=1e-4)
    for step in range(1,len(gray)):
        ids=np.array([i for i,q in enumerate(queries) if q['start']<step and (valid[i] or q['start']==step-1)],int)
        if not len(ids):continue
        old=xy[ids].reshape(-1,1,2);new,fs,error=cv2.calcOpticalFlowPyrLK(gray[step-1],gray[step],old,None,**params);calls+=1
        if new is None or fs is None or error is None:valid[ids]=False;continue
        safe=new.copy();finite=np.isfinite(safe).all((1,2));safe[~finite]=old[~finite]
        back,bs,_=cv2.calcOpticalFlowPyrLK(gray[step],gray[step-1],safe,None,**params);calls+=1
        if back is None or bs is None:valid[ids]=False;continue
        loc=new.reshape(-1,2)
        good=finite & (fs.ravel()==1)&(bs.ravel()==1)&np.isfinite(error.ravel())&(error.ravel()<=SETTINGS['lk_error_max'])
        good &= np.isfinite(back).all((1,2))&(np.linalg.norm(back.reshape(-1,2)-old.reshape(-1,2),axis=1)<=SETTINGS['track_fb_max_px'])
        good &= (loc[:,0]>=6)&(loc[:,0]<634)&(loc[:,1]>=6)&(loc[:,1]<354)
        valid[ids]=good;xy[ids[good]]=loc[good]
    return dict(xy=xy.tolist(),valid=valid.tolist(),status=status,model_calls=0,lk_calls=calls)


def proposals(people,points,queries,track,current,use_rgb):
    if len(track['xy'])!=len(queries) or len(track['valid'])!=len(queries):raise ValueError('Track/query alignment')
    if len(people)!=2:return dict(slots=[None]*len(points),bridges=[],decisions=[])
    inputs=[anchors(p) for p in people];scale=shared_scale(inputs);bridges=[];usable=[]
    for group in sorted({q['group'] for q in queries}):
        moved=[{},{}]
        for i,q in enumerate(queries):
            if q['group']==group and q['kind']=='upper' and track['valid'][i]:moved[q['slot']][q['joint']]=np.asarray(track['xy'][i],float)
        bridge=whole_assignment(inputs,moved,scale);bridges.append(dict(group=group,**bridge))
        if bridge['mapping'] is None:continue
        for i,q in enumerate(queries):
            if q['group']==group and q['kind']!='upper' and track['valid'][i]:
                usable.append(dict(query=i,kind=q['kind'],slot=bridge['mapping'][q['slot']],
                                   xy=track['xy'][i],descriptor=q['descriptor']))
    slots=[];decisions=[]
    for p in points:
        costs=[];evidence=[];descriptor=patch(current,p['xy']) if use_rgb else None
        for slot in (0,1):
            options=[]
            for s in usable:
                if s['slot']!=slot or s['kind']!=p['kind']:continue
                d=float(np.linalg.norm(np.asarray(p['xy'])-s['xy']));a=appearance(descriptor,s['descriptor']) if use_rgb else 0.
                if a is None:continue
                cost=d/SETTINGS['match_radius_px']+(a/SETTINGS['appearance_max']*.5 if use_rgb else 0.)
                options.append(dict(cost=cost,distance_px=d,appearance=a,query=s['query']))
            e=min(options,key=lambda x:(x['cost'],x['query'])) if options else None
            evidence.append(e);costs.append(e['cost'] if e else np.inf)
        winner=int(np.argmin(costs));e=evidence[winner]
        good=(np.isfinite(costs).all() and e is not None and e['distance_px']<=SETTINGS['match_radius_px'] and
              (not use_rgb or e['appearance']<=SETTINGS['appearance_max']) and
              costs[1-winner]-costs[winner]>=SETTINGS['owner_cost_margin'])
        slots.append(winner if good else None)
        decisions.append(dict(proposed_slot=slots[-1],status='supported' if good else 'missing_or_ambiguous_support',evidence=evidence))
    return dict(slots=slots,bridges=bridges,decisions=decisions,usable_lower_queries=len(usable))


def apply_proposal(points,slots,selective):
    if len(points)!=len(slots):raise ValueError('Proposal count')
    pred=deepcopy(points)
    for p,slot in zip(pred,slots):
        p['input_slot']=p['slot'];p['identity_verified']=False;p['measurement_eligible']=False
        p['slot']=slot if slot is not None or selective else p['slot']
        p['ownership_basis']='temporal_model_proposal' if slot is not None else 'withheld' if selective else 'input_slot_fallback'
    # Preserve a kind's baseline in fallback arms when a partial swap violates capacity.
    for kind in ('knee','ankle'):
        counts=Counter(p['slot'] for p in pred if p['kind']==kind and isinstance(p['slot'],int))
        conflict={s for s,n in counts.items() if n>2}
        for p in pred:
            if p['kind']!=kind:continue
            if conflict and not selective:p['slot']=p['input_slot'];p['ownership_basis']='capacity_conflict_baseline'
            elif p['slot'] in conflict:p['slot']=None;p['ownership_basis']='capacity_conflict_withheld'
    return pred
