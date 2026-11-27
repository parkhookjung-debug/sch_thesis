"""Video-plane interaction candidates and raw interval reviews, never injury diagnosis."""
import itertools
import math
import numpy as np
from small_expert_review_v1 import canonical,packet_id,finite

LABELS=('heel_hook_setup_visible','other_leg_control','no_visible_setup','unassessable')
EVIDENCE=('leg_control','heel_control')
SETTINGS=dict(score_min=.3,upper_match_max_px=40.,upper_margin_px=12.,max_gap_s=.35,
    hand_ankle_distance_torso=.35,leg_distance_torso=1.2,dwell_s=.4,
    clinical_threshold=False,injury_probability=None,setup_classifier_trained=False,
    role_and_joint_ownership_verified=False,task='visible heel-hook setup temporal localization',
    primary_mode='stored video; offline interval localization',
    prototype='causal geometry proxy, not evidence of mechanical restraint or heel grip',
    baseline_modes=['hand_foot_only','pair_relational_static','pair_relational_temporal'])


def checked(person):
    xy=np.asarray(person['xy'],float);s=np.asarray(person['scores'],float)
    if xy.shape!=(17,2) or s.shape!=(17,):raise ValueError('Invalid COCO17 contract')
    use=np.isfinite(xy).all(1)&np.isfinite(s)&(s>=SETTINGS['score_min'])
    use&=(xy[:,0]>=0)&(xy[:,0]<640)&(xy[:,1]>=0)&(xy[:,1]<360)
    return xy,use


class InteractionCandidates:
    def __init__(self):self.previous=None;self.last_time=None;self.pending={};self.generation=-1
    def reset(self):self.previous=None;self.pending={}
    def step(self,people,time_s):
        if not finite(time_s) or (self.last_time is not None and time_s<=self.last_time):raise ValueError('Nonmonotone source PTS')
        gap=self.last_time is not None and time_s-self.last_time>SETTINGS['max_gap_s'];self.last_time=time_s
        if gap:self.reset()
        base=dict(time_s=time_s,setup_determined=False,injury_probability=None,identity_verified=False,rows=[])
        if len(people)!=2:self.reset();return dict(base,status='unknown_person_count')
        prepared=[checked(p) for p in people]
        if not all(u[[0,5,6]].all() for _,u in prepared):self.reset();return dict(base,status='unknown_upper_anchors')
        anchors=np.asarray([xy[[0,5,6]] for xy,u in prepared]);continued=False
        if self.previous is not None:
            costs=np.linalg.norm(anchors[:,None,:,:]-self.previous[None,:,:,:],axis=-1).mean(-1)
            mapping=min(itertools.permutations((0,1)),key=lambda m:sum(costs[i,m[i]] for i in (0,1)))
            if not all(costs[i,j]<=SETTINGS['upper_match_max_px'] and
                costs[i,1-j]-costs[i,j]>=SETTINGS['upper_margin_px'] and
                costs[1-i,j]-costs[i,j]>=SETTINGS['upper_margin_px'] for i,j in enumerate(mapping)):
                self.reset();return dict(base,status='unknown_temporal_association')
            order=[mapping.index(i) for i in (0,1)];prepared=[prepared[i] for i in order];anchors=anchors[order];continued=True
        else:
            if abs(anchors[0,0,0]-anchors[1,0,0])<SETTINGS['upper_margin_px']:
                return dict(base,status='unknown_initial_order')
            order=np.argsort(anchors[:,0,0]);prepared=[prepared[i] for i in order];anchors=anchors[order]
            self.generation+=1;self.pending={}
        self.previous=anchors
        scale=[]
        for xy,u in prepared:
            if not u[[5,6,11,12]].all():self.reset();return dict(base,status='unknown_torso_scale')
            lengths=[np.linalg.norm(xy[5]-xy[11]),np.linalg.norm(xy[6]-xy[12])]
            scale.append(float(np.mean(lengths)))
        norm=float(np.mean(scale))
        if not 20<=norm<=240:self.reset();return dict(base,status='unknown_torso_scale')
        rows=[]
        for actor,target in ((0,1),(1,0)):
            ax,au=prepared[actor];tx,tu=prepared[target]
            for side,knee,ankle in (('left',13,15),('right',14,16)):
                key=(actor,target,side);wrists=[j for j in (9,10) if au[j]];knees=[j for j in (13,14) if au[j]]
                row=dict(actor_track=f'g{self.generation}:T{actor}',target_track=f'g{self.generation}:T{target}',
                    side_unverified=side,hand_distance_torso=None,leg_distance_torso=None,
                    hand_foot_only=None,pair_relational_static=None,pair_relational_temporal=None)
                if wrists and knees and tu[knee] and tu[ankle]:
                    hand=float(min(np.linalg.norm(ax[j]-tx[ankle]) for j in wrists)/norm)
                    leg=float(min(np.linalg.norm(ax[j]-tx[knee]) for j in knees)/norm)
                    simple=hand<=SETTINGS['hand_ankle_distance_torso'];rel=simple and leg<=SETTINGS['leg_distance_torso']
                    if rel:self.pending.setdefault(key,time_s)
                    else:self.pending.pop(key,None)
                    temporal=bool(rel and continued and time_s-self.pending[key]>=SETTINGS['dwell_s']-1e-9)
                    row.update(hand_distance_torso=hand,leg_distance_torso=leg,hand_foot_only=simple,
                        pair_relational_static=rel,pair_relational_temporal=temporal)
                else:self.pending.pop(key,None)
                rows.append(row)
        return dict(base,status='geometry_only_unverified',continued=continued,torso_scale_px=norm,rows=rows)


def blank_review(packet,slot):
    if slot not in ('1','2'):raise ValueError('Invalid reviewer slot')
    return dict(schema=1,packet_id=packet['packet_id'],reviewer_slot=slot,reviewer_name='',
        expert_confirmed=False,prediction_exposure='unreviewed',annotation_source='human',model_assisted=False,
        two_people_single_camera_confirmed=False,submitted=False,intervals=[],notes='')


def validate_review(review,packet,slot):
    base=blank_review(packet,slot)
    if not isinstance(review,dict) or set(review)!=set(base):raise ValueError('Unexpected review fields')
    for k in ('schema','packet_id','reviewer_slot','annotation_source','model_assisted'):
        if type(review[k])!=type(base[k]) or review[k]!=base[k]:raise ValueError('Provenance changed')
    for k in ('expert_confirmed','two_people_single_camera_confirmed','submitted'):
        if type(review[k]) is not bool:raise ValueError('Invalid confirmation')
    if not isinstance(review['reviewer_name'],str) or len(review['reviewer_name'])>100:raise ValueError('Invalid reviewer name')
    if not isinstance(review['notes'],str) or len(review['notes'])>2000:raise ValueError('Invalid notes')
    if review['prediction_exposure'] not in ('unreviewed','no','yes','uncertain'):raise ValueError('Invalid exposure')
    if not isinstance(review['intervals'],list) or len(review['intervals'])>500:raise ValueError('Invalid intervals')
    ids=set();duration=packet['duration_s'];fields={'id','start_s','end_s','label','actor','target','side','evidence','notes'}
    for row in review['intervals']:
        if not isinstance(row,dict) or set(row)!=fields:raise ValueError('Invalid interval fields')
        if not finite(row['start_s']) or not finite(row['end_s']):raise ValueError('Invalid interval time')
    ordered=sorted(review['intervals'],key=lambda x:x['start_s'])
    covered=0.;last_end=0.;gaps=[]
    for row in ordered:
        if not isinstance(row,dict) or set(row)!=fields:raise ValueError('Invalid interval fields')
        ident=row['id']
        if not isinstance(ident,str) or not 1<=len(ident)<=80 or ident in ids:raise ValueError('Invalid interval ID')
        ids.add(ident);a,b=row['start_s'],row['end_s']
        if not finite(a) or not finite(b) or not 0<=a<b<=duration:raise ValueError('Invalid interval span')
        if a<last_end-1e-6:raise ValueError('Overlapping intervals')
        if a>last_end+1e-6:gaps.append([last_end,a])
        covered+=b-a;last_end=b
        if row['label'] not in LABELS or row['actor'] not in ('A','B','unknown') or row['target'] not in ('A','B','unknown') or row['side'] not in ('left','right','unknown'):raise ValueError('Invalid interval label/roles')
        if not isinstance(row['evidence'],list) or any(x not in EVIDENCE for x in row['evidence']) or len(set(row['evidence']))!=len(row['evidence']):raise ValueError('Invalid evidence')
        if not isinstance(row['notes'],str) or len(row['notes'])>1000:raise ValueError('Invalid interval notes')
        if row['label']=='heel_hook_setup_visible':
            if row['actor']=='unknown' or row['target']=='unknown' or row['actor']==row['target'] or set(row['evidence'])!=set(EVIDENCE):raise ValueError('Visible setup needs distinct roles and both visible evidence codes')
        elif row['evidence'] or any(row[k]!='unknown' for k in ('actor','target','side')):
            raise ValueError('Non-target labels must use unknown roles and no setup evidence')
    if last_end<duration-1e-6:gaps.append([last_end,duration])
    if review['submitted'] and (gaps or not ordered or ordered[0]['start_s']!=0 or ordered[-1]['end_s']!=duration or
        any(a['end_s']!=b['start_s'] for a,b in zip(ordered,ordered[1:])) or
        not review['reviewer_name'].strip() or not review['expert_confirmed'] or
        not review['two_people_single_camera_confirmed'] or review['prediction_exposure']=='unreviewed'):
        raise ValueError('Submission requires complete interval coverage and reviewer confirmations')
    return dict(covered_s=covered,duration_s=duration,gaps=gaps,interval_count=len(ordered),
        submitted=review['submitted'],ground_truth_approved=False)


def interval_reference(packet,first,second):
    for s,r in (('1',first),('2',second)):validate_review(r,packet,s)
    result=dict(status='awaiting_setup_reviews',metrics=None,consensus=[],disagreements=[],
        model_accuracy=None,injury_probability=None)
    if not all(r['submitted'] for r in (first,second)):return result
    if first['reviewer_name'].strip().casefold()==second['reviewer_name'].strip().casefold():
        result['status']='distinct_reviewers_required';return result
    if any(r['prediction_exposure']!='no' for r in (first,second)):
        result['status']='prior_prediction_exposure_not_independent';return result
    boundaries=sorted({0.,packet['duration_s'],*(x[k] for r in (first,second) for x in r['intervals'] for k in ('start_s','end_s'))})
    for a,b in zip(boundaries,boundaries[1:]):
        active=[next(x for x in r['intervals'] if x['start_s']<=a and b<=x['end_s']) for r in (first,second)]
        left,right=active
        agree=left['label']==right['label'] and (left['label']!='heel_hook_setup_visible' or
            all(left[k]==right[k] for k in ('actor','target','side')))
        if agree:
            result['consensus'].append(dict(start_s=a,end_s=b,label=left['label'],
                actor=left['actor'] if left['label']=='heel_hook_setup_visible' else 'unknown',
                target=left['target'] if left['label']=='heel_hook_setup_visible' else 'unknown',
                side=left['side'] if left['label']=='heel_hook_setup_visible' else 'unknown',
                onset_censored=a==0.,offset_censored=b==packet['duration_s']))
        else:result['disagreements'].append(dict(start_s=a,end_s=b,reason='label_or_role_disagreement'))
    merged=[]
    for row in result['consensus']:
        if merged and merged[-1]['end_s']==row['start_s'] and all(merged[-1][k]==row[k] for k in ('label','actor','target','side')):
            merged[-1]['end_s']=row['end_s'];merged[-1]['offset_censored']=row['offset_censored']
        else:merged.append(row)
    result['consensus']=merged
    result['status']='provisional_setup_intervals_not_adjudicated'
    result['agreed_assessable_s']=sum(x['end_s']-x['start_s'] for x in result['consensus'] if x['label']!='unassessable')
    return result
