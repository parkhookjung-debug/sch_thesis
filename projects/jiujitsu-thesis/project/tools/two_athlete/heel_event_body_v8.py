"""Missingness-aware hand/heel geometry; agreement is not physical ownership proof."""
import numpy as np

SETTINGS=dict(score_min=.3,min_hand_points=6,min_hand_tips=2,body_alignment_floor_px=8.,
              body_alignment_torso=.2,cross_person_margin_px=8.,hand_heel_distance_torso=.25,
              leg_context_distance_torso=1.2,min_segment_px=8.,max_derivative_gap_s=.35,
              visibility_verified=False,identity_verified=False,clinical_threshold=False)
SIDES={'left':(11,13,15,19,17,18),'right':(12,14,16,22,20,21)}
HANDS={'left':(9,91),'right':(10,112)}


def points(person,count):
    xy=np.asarray(person['xy'],float);scores=np.asarray(person['scores'],float)
    if xy.shape!=(count,2) or scores.shape!=(count,):raise ValueError('Named keypoint shape mismatch')
    valid=np.isfinite(xy).all(1)&np.isfinite(scores)&(scores>=SETTINGS['score_min'])
    valid&=(xy[:,0]>=0)&(xy[:,0]<640)&(xy[:,1]>=0)&(xy[:,1]<360)
    return xy,valid


def angle(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=(2,) or b.shape!=(2,) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Finite2D vectors required')
    norm=np.linalg.norm(a)*np.linalg.norm(b)
    if norm<1e-8:return None
    return float(np.degrees(np.arccos(np.clip(np.dot(a,b)/norm,-1,1))))


def aligned(body,whole,other,scale):
    bx,bv=points(body,17);wx,wv=points(whole,133);ox,ov=points(other,17)
    common=[k for k in (5,6,11,12) if bv[k] and wv[k]]
    rival=[k for k in common if ov[k]]
    tolerance=max(8.,.2*scale)
    if len(common)<2 or not any(k in (5,6) for k in common):return dict(usable=False,reason='missing_common_upper_anchors')
    own=float(np.linalg.norm(bx[common]-wx[common],axis=1).mean())
    if own>tolerance:return dict(usable=False,reason='body_model_disagreement',own_distance_px=own)
    if len(rival)<2:return dict(usable=False,reason='cross_person_margin_unavailable',own_distance_px=own)
    own_rival=float(np.linalg.norm(bx[rival]-wx[rival],axis=1).mean())
    other_rival=float(np.linalg.norm(ox[rival]-wx[rival],axis=1).mean())
    if other_rival-own_rival<8.:return dict(usable=False,reason='ambiguous_cross_person_alignment',own_distance_px=own)
    return dict(usable=True,reason='two_model_geometry_agreement_only',own_distance_px=own,
                other_margin_px=other_rival-own_rival,physical_identity_verified=False)


def limb(body,whole,side,scale):
    bx,bv=points(body,17);wx,wv=points(whole,133);hip,knee,ankle,heel,toe1,toe2=SIDES[side]
    empty=dict(usable=False,heel_xy=None,projected_knee_interior_deg=None,
               projected_shank_foot_axis_deg=None,anatomy_verified=False)
    if not all(bv[k] and wv[k] for k in (hip,knee,ankle)):
        return dict(empty,reason='missing_named_leg_chain')
    if max(np.linalg.norm(bx[k]-wx[k]) for k in (hip,knee,ankle))>max(8.,.2*scale):
        return dict(empty,reason='lower_chain_model_disagreement')
    if not all(wv[k] for k in (heel,toe1,toe2)):return dict(empty,reason='missing_heel_or_toes')
    upper=wx[hip]-wx[knee];lower=wx[ankle]-wx[knee];foot=(wx[toe1]+wx[toe2])*.5-wx[heel]
    if min(np.linalg.norm(upper),np.linalg.norm(lower))<8 or np.linalg.norm(foot)<5:
        return dict(empty,reason='collapsed_projected_segment')
    if np.linalg.norm(wx[heel]-wx[ankle])>.5*scale or np.linalg.norm(foot)>scale:
        return dict(empty,reason='unsupported_projected_foot_geometry')
    return dict(usable=True,reason='projected_geometry_only',heel_xy=wx[heel].tolist(),
                projected_knee_interior_deg=angle(upper,lower),projected_shank_foot_axis_deg=angle(lower,foot),
                anatomy_verified=False)


def hand_points(body,whole,side,scale):
    bx,bv=points(body,17);wx,wv=points(whole,133);wrist,root=HANDS[side]
    indices=[i for i in range(root,root+21) if wv[i]];tips=[root+i for i in (4,8,12,16,20) if wv[root+i]]
    if not bv[wrist] or not wv[wrist] or not wv[root] or len(indices)<6 or len(tips)<2:return []
    if max(np.linalg.norm(wx[wrist]-bx[wrist]),np.linalg.norm(wx[root]-wx[wrist]))>max(8.,.2*scale):return []
    if any(np.linalg.norm(wx[i]-wx[wrist])>.6*scale for i in indices):return []
    return [wx[i] for i in indices]


def relations(body_result,people,whole,stream_id):
    if body_result['status']!='geometry_only_unverified' or len(people)!=2 or whole is None or len(whole)!=2:
        return dict(status='unknown_pair_or_tracking',rows=[],alignment=[],measurements=[])
    order=body_result['detection_order'];ordered=[people[i] for i in order];ordered_whole=[whole[i] for i in order]
    scale=body_result['torso_scale_px'];quality=[aligned(ordered[i],ordered_whole[i],ordered[1-i],scale) for i in (0,1)]
    result=[];measurements={}
    for base in body_result['rows']:
        actor=int(base['actor_track'][-1]);target=1-actor;side=base['side_unverified']
        row=dict(actor_candidate_track=stream_id+':'+base['actor_track'],target_candidate_track=stream_id+':'+base['target_track'],
                 side_unverified=side,hand_heel_distance_torso=None,hand_heel_static_proxy=None,
                 hand_heel_continued_proxy=None,physical_contact_verified=False,identity_verified=False,
                 reason='upper_alignment_unavailable')
        if all(q['usable'] for q in quality):
            leg=limb(ordered[target],ordered_whole[target],side,scale)
            key=(row['target_candidate_track'],side)
            measurements[key]=dict(target_candidate_track=key[0],side_unverified=side,**leg)
            hands=[p for hand in HANDS for p in hand_points(ordered[actor],ordered_whole[actor],hand,scale)]
            if leg['usable'] and hands and base['leg_distance_torso'] is not None:
                distance=float(min(np.linalg.norm(p-np.asarray(leg['heel_xy'])) for p in hands)/scale)
                proxy=distance<=.25 and base['leg_distance_torso']<=1.2
                row.update(hand_heel_distance_torso=distance,hand_heel_static_proxy=proxy,
                           hand_heel_continued_proxy=bool(proxy and body_result['continued']),reason='2D_proximity_not_contact')
            else:row['reason']=leg['reason'] if not leg['usable'] else 'fine_hand_or_leg_context_unavailable'
        result.append(row)
    return dict(status='unverified_relation_candidates',rows=result,alignment=quality,
                measurements=list(measurements.values()),tracking_continued=body_result['continued'])


def derivative(previous,current,time_s):
    if previous is None or not current['usable']:return None
    dt=time_s-previous['time_s']
    if not 0<dt<=.35 or not previous['usable']:return None
    return dict(projected_knee_deg_per_s=(current['projected_knee_interior_deg']-previous['projected_knee_interior_deg'])/dt,
                projected_shank_foot_deg_per_s=(current['projected_shank_foot_axis_deg']-previous['projected_shank_foot_axis_deg'])/dt,
                clinical_angular_velocity=False)
