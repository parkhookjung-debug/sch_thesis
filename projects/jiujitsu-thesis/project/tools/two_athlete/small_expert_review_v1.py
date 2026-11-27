"""Small raw-only human review and provisional, owner-conditioned local evaluation."""
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

KEYS=('new_002','new_010','new_018')
JOINTS=('nose','left_knee','right_knee','left_ankle','right_ankle')
COCO={'nose':0,'left_knee':13,'right_knee':14,'left_ankle':15,'right_ankle':16}
STATES=('unreviewed','visible','occluded','out_of_frame','side_uncertain','owner_uncertain')
IDENTITIES=('unreviewed','identifiable','uncertain','not_visible')
SETTINGS=dict(agreement_px=8.,hit_px=10.,owner_nose_max_px=35.,owner_assignment_margin_px=12.,
    rival_distance_margin_px=8.,units='640x360 analysis pixels',primary='side-free within-human-owner hit fraction at 10px',
    annotation_source='human raw-only; NO AI-prefilled coordinates',
    reference='two-reviewer provisional consensus, not adjudicated clinical ground truth',
    missing_predictions='misses remain in the reference denominator',
    extra_predictions='unverified extras, never automatically false positives',
    all_methods_same_intended_owner='current RTMO nose of each input target row',
    eligibility='two submitted distinct named self-declared BJJ experts, no prior prediction exposure',
    clinical_warning=None,certified_independent_test=False)


def canonical(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf-8')


def packet_id(packet):return hashlib.sha256(canonical(packet)).hexdigest()


def blank(packet,slot):
    if slot not in ('1','2'):raise ValueError('Invalid reviewer slot')
    athlete=lambda:dict(identity='unreviewed',points={j:dict(state='unreviewed',xy=None) for j in JOINTS})
    return dict(schema=1,packet_id=packet['packet_id'],reviewer_slot=slot,reviewer_name='',
        expert_confirmed=False,prediction_exposure='unreviewed',annotation_source='human',model_assisted=False,
        submitted=False,frames={f['key']:dict(athletes={a:athlete() for a in ('A','B')},notes='') for f in packet['frames']})


def finite(x):return type(x) in (int,float) and math.isfinite(x)


def validate(review,packet,slot):
    base=blank(packet,slot)
    if not isinstance(review,dict) or set(review)!=set(base):raise ValueError('Unexpected review fields')
    for k in ('schema','packet_id','reviewer_slot','annotation_source','model_assisted'):
        if type(review[k])!=type(base[k]) or review[k]!=base[k]:raise ValueError('Immutable provenance changed')
    if not isinstance(review['reviewer_name'],str) or len(review['reviewer_name'])>100:raise ValueError('Invalid reviewer name')
    if type(review['expert_confirmed']) is not bool or type(review['submitted']) is not bool:raise ValueError('Invalid attestation')
    if review['prediction_exposure'] not in ('unreviewed','no','yes','uncertain'):raise ValueError('Invalid exposure declaration')
    if not isinstance(review['frames'],dict) or set(review['frames'])!=set(base['frames']):raise ValueError('Changed frame set')
    reviewed=visible=0
    for f in packet['frames']:
        row=review['frames'][f['key']]
        if not isinstance(row,dict) or set(row)!= {'athletes','notes'} or not isinstance(row['notes'],str) or len(row['notes'])>2000:raise ValueError('Invalid notes')
        if not isinstance(row['athletes'],dict) or set(row['athletes'])!={'A','B'}:raise ValueError('Invalid athletes')
        for a in row['athletes'].values():
            if not isinstance(a,dict) or set(a)!={'identity','points'} or a['identity'] not in IDENTITIES or not isinstance(a['points'],dict) or set(a['points'])!=set(JOINTS):raise ValueError('Invalid identity/joint set')
            if review['submitted'] and a['identity']=='unreviewed':raise ValueError('Identity incomplete')
            for point in a['points'].values():
                if not isinstance(point,dict) or set(point)!={'state','xy'} or point['state'] not in STATES:raise ValueError('Invalid point state')
                state,xy=point['state'],point['xy']
                if state=='visible':
                    if (a['identity']!='identifiable' or not isinstance(xy,list) or len(xy)!=2 or not all(finite(v) for v in xy)
                        or not 0<=xy[0]<f['width'] or not 0<=xy[1]<f['height']):raise ValueError('Visible point requires identified owner and in-frame coordinate')
                    visible+=1
                elif xy is not None:raise ValueError('Unseen or uncertain point must have no coordinate')
                if review['submitted'] and state=='unreviewed':raise ValueError('Point review incomplete')
                reviewed+=state!='unreviewed'
    if review['submitted'] and (not review['reviewer_name'].strip() or not review['expert_confirmed'] or review['prediction_exposure']=='unreviewed'):
        raise ValueError('Submission requires name, expert attestation and exposure declaration')
    return dict(reviewed=reviewed,total=30,visible=visible,submitted=review['submitted'],ground_truth_approved=False)


def references(packet,first,second):
    for slot,doc in (('1',first),('2',second)):validate(doc,packet,slot)
    result=dict(status='awaiting_two_independent_reviews',frames={},disagreements=[],
        eligible_lower_points=0,eligible_owner_frames=0,possible_lower_points=24,
        shared_visible_pairs=0,point_distance_mean_px=None,agreement_threshold_px=SETTINGS['agreement_px'])
    if not all(r['submitted'] for r in (first,second)):return result
    if first['reviewer_name'].strip().casefold()==second['reviewer_name'].strip().casefold():
        result['status']='distinct_reviewers_required';return result
    if any(r['prediction_exposure']!='no' for r in (first,second)):
        result['status']='prior_prediction_exposure_not_independent';return result
    distances=[]
    for f in packet['frames']:
        key=f['key'];consensus={a:{} for a in ('A','B')}
        for athlete in ('A','B'):
            p,q=[r['frames'][key]['athletes'][athlete] for r in (first,second)]
            identity=p['identity']==q['identity']=='identifiable'
            for j in JOINTS:
                x,y=p['points'][j],q['points'][j]
                reason=None
                if x['state']!=y['state']:reason='state_disagreement'
                elif x['state']=='visible':
                    distance=float(np.linalg.norm(np.asarray(x['xy'])-y['xy']));distances.append(distance)
                    if not identity:reason='identity_disagreement'
                    elif distance>SETTINGS['agreement_px']:reason='coordinate_disagreement'
                    else:consensus[athlete][j]=(np.mean([x['xy'],y['xy']],axis=0)).tolist()
                elif p['identity']!=q['identity']:reason='identity_disagreement'
                if reason:result['disagreements'].append(dict(frame=key,athlete=athlete,joint=j,reason=reason))
        # Independent human nose anchors establish the intended owner. No prediction supplies this reference.
        owner_eligible=all('nose' in consensus[a] for a in ('A','B'))
        result['eligible_owner_frames']+=owner_eligible
        result['frames'][key]=dict(athletes=consensus,owner_eligible=owner_eligible)
        if owner_eligible:result['eligible_lower_points']+=sum(j!='nose' for a in consensus.values() for j in a)
    result.update(status='provisional_consensus_not_adjudicated' if result['eligible_lower_points'] else 'no_eligible_reference',
        shared_visible_pairs=len(distances),point_distance_mean_px=float(np.mean(distances)) if distances else None)
    return result


def owner_mapping(anchors,reference):
    if len(anchors)!=2 or not all('nose' in reference[a] for a in ('A','B')):return None
    xy=np.asarray(anchors,float)
    if xy.shape!=(2,2) or not np.isfinite(xy).all():return None
    targets=np.asarray([reference[a]['nose'] for a in ('A','B')])
    costs=np.linalg.norm(xy[:,None,:]-targets[None,:,:],axis=2)
    rows,cols=linear_sum_assignment(costs)
    mapping=cols[np.argsort(rows)]
    for a,b in enumerate(mapping):
        if (costs[a,b]>SETTINGS['owner_nose_max_px'] or costs[a,1-b]-costs[a,b]<SETTINGS['owner_assignment_margin_px']
            or costs[1-a,b]-costs[a,b]<SETTINGS['owner_assignment_margin_px']):return None
    return {i:'AB'[j] for i,j in enumerate(mapping)}


def evaluate(packet,first,second,predictions):
    ref=references(packet,first,second)
    result=dict(status=ref['status'],reference_summary={k:v for k,v in ref.items() if k!='frames'},metrics=None,
        settings=copy.deepcopy(SETTINGS),clinical_warning=None,certified_independent_test=False,
        interpretation='Small adapted development segment only; no clinical risk or model superiority claim')
    if ref['status']!='provisional_consensus_not_adjudicated':return result
    methods=packet['methods'];stats={m:dict(eligible_visible_points=0,hits_at_10px=0,matched_points=0,
        missing_points=0,matched_error_sum_px=0.,unverified_extra_candidates=0,owner_mapped_frames=0,
        owner_mapping_failed_frames=0,unmapped_candidates=0,cross_owner_near_miss_candidates=0,named_eligible_points=0,named_hits_at_10px=0) for m in methods}
    frame_details=[]
    for f in packet['frames']:
        key=f['key'];r=ref['frames'][key]
        if not r['owner_eligible']:continue
        data=predictions[key];mapping=owner_mapping(data['target_noses'],r['athletes'])
        for method in methods:
            s=stats[method];s['owner_mapped_frames']+=mapping is not None;s['owner_mapping_failed_frames']+=mapping is None
            points=data['conditions'][method];counts={}
            for p in points:
                if (type(p['owner']) is not int or p['owner'] not in (0,1) or p['kind'] not in ('knee','ankle') or len(p['xy'])!=2
                    or not all(finite(x) for x in p['xy'])):raise ValueError('Malformed prediction')
                group=(p['owner'],p['kind']);counts[group]=counts.get(group,0)+1
                if counts[group]>2:raise ValueError('Different candidate budget: maximum two per owner/kind')
            if mapping is None:s['unmapped_candidates']+=len(points)
            matches=[]
            for athlete in ('A','B'):
                for kind in ('knee','ankle'):
                    gt=[(j,xy) for j,xy in r['athletes'][athlete].items() if j.endswith('_'+kind)]
                    pred=[p for p in points if mapping is not None and mapping[p['owner']]==athlete and p['kind']==kind]
                    s['eligible_visible_points']+=len(gt)
                    if gt and pred:
                        costs=np.linalg.norm(np.asarray([p['xy'] for p in pred])[:,None,:]-np.asarray([q[1] for q in gt])[None,:,:],axis=2)
                        rows,cols=linear_sum_assignment(costs)
                        for a,b in zip(rows,cols):
                            distance=float(costs[a,b]);s['matched_error_sum_px']+=distance
                            s['hits_at_10px']+=distance<=SETTINGS['hit_px'];s['matched_points']+=1
                            matches.append(dict(athlete=athlete,kind=kind,joint=gt[b][0],distance_px=distance,
                                hit=distance<=SETTINGS['hit_px']))
                        s['missing_points']+=len(gt)-len(rows);s['unverified_extra_candidates']+=len(pred)-len(rows)
                    else:s['missing_points']+=len(gt);s['unverified_extra_candidates']+=len(pred)
                    if method!='BUCTD_independent80':
                        for j,xy in gt:
                            s['named_eligible_points']+=1
                            candidates=[p for p in pred if p.get('joint_index')==COCO[j]]
                            s['named_hits_at_10px']+=any(np.linalg.norm(np.asarray(p['xy'])-xy)<=SETTINGS['hit_px'] for p in candidates)
                    rival='B' if athlete=='A' else 'A'
                    other=[xy for j,xy in r['athletes'][rival].items() if j.endswith('_'+kind)]
                    if gt and other:
                        for p in pred:
                            own=min(np.linalg.norm(np.asarray(p['xy'])-xy) for _,xy in gt)
                            near=min(np.linalg.norm(np.asarray(p['xy'])-xy) for xy in other)
                            if near<=SETTINGS['hit_px'] and own-near>=SETTINGS['rival_distance_margin_px']:
                                s['cross_owner_near_miss_candidates']+=1
            frame_details.append(dict(frame=key,method=method,owner_mapping=mapping,matches=matches))
    for method,s in stats.items():
        denominator=s['eligible_visible_points']
        s['owner_conditioned_sidefree_hit_fraction_at_10px']=s['hits_at_10px']/denominator if denominator else None
        s['mean_error_of_matched_points_px']=s['matched_error_sum_px']/s['matched_points'] if s['matched_points'] else None
        s['named_hit_fraction_at_10px']=s['named_hits_at_10px']/s['named_eligible_points'] if s['named_eligible_points'] else None
    result.update(metrics=stats,frame_details=frame_details)
    return result
