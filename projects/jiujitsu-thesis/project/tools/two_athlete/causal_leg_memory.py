"""Causal RGB/flow-guided current shank association under provisional upper tracks."""
import copy

import cv2
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform

from upper_hypothesis_groups import observation
from upper_sequence_tracker import conservative_assignment

ARMS=('frame_group','flow_memory','flow_appearance')
SIDES=('left','right')
SETTINGS=dict(max_gap_s=.25,confirmations=3,merge_px=6.,match_shoulder_scales=.45,
    appearance_weight=.25,max_appearance_distance=.65,patch_radius=5,
    interpolation=False,future_frames=False,measurement_eligible=False,
    athlete_identity_verified=False,automatic_deployment=False)


def descriptor(image,points):
    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:raise ValueError('BGR uint8 image required')
    p=np.asarray(points,float);h,w=image.shape[:2]
    if p.shape!=(2,2) or not np.isfinite(p).all() or not ((p[:,0]>=0)&(p[:,0]<w)&(p[:,1]>=0)&(p[:,1]<h)).all():raise ValueError('Current in-frame shank required')
    mask=np.zeros((h,w),np.uint8)
    for xy in np.linspace(p[0],p[1],7):cv2.circle(mask,tuple(np.rint(xy).astype(int)),SETTINGS['patch_radius'],255,-1)
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    hist=cv2.calcHist([hsv],[0,1,2],mask,[8,4,4],[0,180,0,256,0,256]).reshape(-1).astype(float)
    if hist.sum()<=0:raise ValueError('Empty appearance mask')
    return hist/hist.sum()


def appearance_distance(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.shape!=(128,) or b.shape!=(128,) or not np.isfinite([a,b]).all() or (a<0).any() or (b<0).any() or not np.isclose(a.sum(),1) or not np.isclose(b.sum(),1):raise ValueError('Normalized HSV histograms required')
    return float(np.sqrt(max(0.,1-float(np.sqrt(a*b).sum()))))


def candidates(people,image):
    h,w=image.shape[:2];result=[]
    for index,person in enumerate(people):
        obs=observation(person,w,h)
        for side,k,a,hip in (('left',13,15,11),('right',14,16,12)):
            if not obs['valid'][k] or not obs['valid'][a]:continue
            xy=obs['xy'][[k,a]]
            if np.linalg.norm(xy[0]-xy[1])<4:continue
            result.append(dict(source_index=index,side=side,xy=xy.tolist(),
                joints=[k,a],scores=obs['scores'][[k,a]].tolist(),
                proposed_hip=obs['xy'][hip].tolist() if obs['valid'][hip] else None,
                descriptor=descriptor(image,xy).tolist(),source='unchanged_current_rtmo_skeleton'))
    return result


def clusters(pool):
    if len(pool)<2:return [[0]] if pool else []
    distance=np.zeros((len(pool),len(pool)))
    for i,a in enumerate(pool):
        for j,b in enumerate(pool[:i]):distance[i,j]=distance[j,i]=float(np.linalg.norm(np.asarray(a['xy'])-b['xy'],axis=1).max())
    labels=fcluster(linkage(squareform(distance),method='complete'),SETTINGS['merge_px'],criterion='distance')
    return sorted([[i for i,v in enumerate(labels) if v==label] for label in set(labels)],key=min)


class PairSelector:
    def __init__(self):self.ids=None;self.shot=None;self.expired=set()

    def step(self,groups,upper,width,height,shot):
        if shot!=self.shot:self.ids=None;self.shot=shot;self.expired=set()
        self.expired.update(upper['expired_ids'])
        if self.ids is not None and set(self.ids).issubset(self.expired):self.ids=None
        if self.ids is None:
            eligible=[]
            for g,row in zip(groups,upper['rows']):
                obs=observation(dict(xy=g['representative_xy'],scores=g['representative_scores']),width,height)
                if row['track_id'] is not None and row['state']=='continued' and obs['eligible']:
                    eligible.append((-obs['scale'],row['track_id']))
            if len(eligible)>=2:self.ids=sorted(t for _,t in sorted(eligible)[:2])
        return copy.deepcopy(self.ids)


class LegMemory:
    def __init__(self,mode,flow_provider):
        if mode not in ARMS or not callable(flow_provider):raise ValueError('Invalid memory mode/provider')
        self.mode=mode;self.flow=flow_provider;self.memory={};self.shot=None;self.last_pts=None

    def step(self,pool,groups,upper,pair,image,pts,shot):
        if not np.isfinite(pts) or self.last_pts is not None and pts<=self.last_pts:raise ValueError('Increasing finite PTS required')
        if len(groups)!=len(upper['rows']) or pair is not None and (len(pair)!=2 or len(set(pair))!=2):raise ValueError('Invalid provisional pair/group input')
        reset=self.shot is not None and self.shot!=shot
        if self.shot!=shot:self.memory={};self.shot=shot
        self.last_pts=pts;gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        for key in list(self.memory):
            if pts-self.memory[key]['pts']>SETTINGS['max_gap_s']:del self.memory[key]
        if pair is None:return dict(mode=self.mode,pair_ids=None,decisions=[],shot_reset=reset,identity_verified=False,measurement_eligible=False,risk_warning=None)
        tracks={row['track_id']:(g,row) for g,row in zip(groups,upper['rows']) if row['track_id'] is not None}
        forbidden={s for g,row in zip(groups,upper['rows']) if row['track_id'] not in pair and row['track_id'] is not None and row['state']=='continued' for s in g['source_indices']}
        active_pool=[c for c in pool if c['source_index'] not in forbidden];physical=clusters(active_pool)
        rows=[(tid,side) for tid in pair for side in SIDES]
        cost=np.ones((4,len(physical)))*1e6;chosen={};decisions=[];bootstrap={}
        for row_index,(tid,side) in enumerate(rows):
            d=dict(track_id=tid,side=side,status='upper_unavailable',candidate=None,xy=None,
                margin=None,cost=None,hip=None,identity_verified=False,measurement_eligible=False,risk_warning=None,
                projected_knee_angle_deg=None,history_pts=None)
            decisions.append(d);key=(tid,side)
            if tid not in tracks or tracks[tid][1]['state']!='continued':
                if key in self.memory:self.memory[key]['streak']=0
                continue
            g,_=tracks[tid];obs=observation(dict(xy=g['representative_xy'],scores=g['representative_scores']),image.shape[1],image.shape[0])
            if not obs['eligible']:continue
            old=self.memory.get(key) if self.mode!='frame_group' else None
            prior=None
            if old is not None:
                prior,_=self.flow(old['gray'],gray,{13:old['xy'][0],15:old['xy'][1]},old['pts'],pts)
                d['history_pts']=old['pts']
                if 13 not in prior or 15 not in prior:d['status']='flow_unavailable';old['streak']=0;continue
                prior=np.array([prior[13],prior[15]])
            owned_clusters=[j for j,indices in enumerate(physical) if any(active_pool[i]['side']==side and active_pool[i]['source_index'] in g['source_indices'] for i in indices)]
            if old is None and self.mode!='frame_group' and len(owned_clusters)!=1:
                d['status']='bootstrap_ambiguous_or_missing';continue
            bootstrap[key]=old is None;d['status']='assignment_withheld'
            for column,indices in enumerate(physical):
                possibilities=[]
                for i in indices:
                    c=active_pool[i]
                    if c['side']!=side:continue
                    if old is None:
                        if c['source_index'] not in g['source_indices']:continue
                        value=.5*(1-float(np.clip(np.mean(c['scores']),0,1)))
                    else:
                        distance=float(np.linalg.norm(np.asarray(c['xy'])-prior,axis=1).max())
                        distance/=SETTINGS['match_shoulder_scales']*min(obs['scale'],old['scale'])
                        if distance>=1:continue
                        value=distance
                        if self.mode=='flow_appearance':
                            app=appearance_distance(old['descriptor'],c['descriptor'])
                            if app>SETTINGS['max_appearance_distance']:continue
                            value=(1-SETTINGS['appearance_weight'])*distance+SETTINGS['appearance_weight']*app
                    possibilities.append((value,c['source_index'],i))
                if possibilities:
                    value,_,index=min(possibilities);cost[row_index,column]=value;chosen[row_index,column]=active_pool[index]
        matches=conservative_assignment(cost);matched={r for r,c,m in matches}
        for row_index,(tid,side) in enumerate(rows):
            if row_index not in matched and (tid,side) in self.memory:self.memory[tid,side]['streak']=0
        for row_index,column,margin in matches:
            tid,side=rows[row_index];key=(tid,side);c=chosen[row_index,column];d=decisions[row_index]
            old=self.memory.get(key);streak=old['streak']+1 if old is not None else 1
            g,_=tracks[tid];obs=observation(dict(xy=g['representative_xy'],scores=g['representative_scores']),image.shape[1],image.shape[0])
            if self.mode!='frame_group':self.memory[key]=dict(xy=copy.deepcopy(c['xy']),descriptor=c['descriptor'],gray=gray.copy(),pts=pts,scale=obs['scale'],streak=streak)
            d.update(candidate=copy.deepcopy(c),cost=float(cost[row_index,column]),margin=margin)
            if self.mode!='frame_group' and streak<SETTINGS['confirmations']:d['status']='bootstrap_tentative'
            else:d.update(status='current_shank_unverified',xy=copy.deepcopy(c['xy']))
        return dict(mode=self.mode,pair_ids=pair,decisions=decisions,shot_reset=reset,
            identity_verified=False,measurement_eligible=False,risk_warning=None)
