"""Same-RGB conditional generation diagnostics; neither prompts nor responses are GT."""
import numpy as np
from heel_event_body_v8 import points
from heel_event_pair_v9 import torso
from heel_event_rotation_v10 import bounded_box

TORSO = (5,6,11,12)
ARMS = ('blank','own_torso','swapped_torso')
ARCHITECTURES = ('prenet','coam')
SETTINGS = dict(architectures=list(ARCHITECTURES),arms=list(ARMS),condition_indices=list(TORSO),
                same_shared_rgb_for_both_slots=True,shared_crop='union of current selected boxes',
                lower_joint_condition=False,hip_is_input_anchor_not_independent_target=True,
                model_heatmap_peak_is_probability=False,upper_preference_margin_px=8.,
                lower_joint_close_px=6.,source_chain_tolerance_floor_px=8.,source_chain_tolerance_torso=.2,
                lower_outputs_are_unverified_candidates=True,flip_test=True,training_steps=0,
                independent_accuracy=None,measurements_enabled=False)


def shared_box(people):
    if len(people)!=2:
        raise ValueError('Two current selected candidates required')
    boxes = np.asarray([bounded_box(p['box_xyxy'],640,360) for p in people])
    return [float(boxes[:,0].min()),float(boxes[:,1].min()),float(boxes[:,2].max()),float(boxes[:,3].max())]


def conditions(people,arm):
    if arm not in ARMS or len(people)!=2:
        raise ValueError('Known condition and two current candidates required')
    xy = np.zeros((2,17,2),np.float32)
    valid = np.zeros((2,17),bool)
    for i,p in enumerate(people):
        if p.get('search_only'):
            raise ValueError('Transported search coordinates cannot become current prompts')
        observed,use = points(p,17)
        ids = [j for j in TORSO if use[j]]
        if not any(j in (5,6) for j in ids) or not any(j in (11,12) for j in ids):
            raise ValueError('Current shoulder and hip anchors required')
        xy[i,ids] = observed[ids]
        valid[i,ids] = True
    if arm=='blank':
        xy[:] = 0
        valid[:] = False
    elif arm=='swapped_torso':
        xy,valid = xy[::-1].copy(),valid[::-1].copy()
    return xy,valid


def decoded(prediction):
    xy = np.asarray(prediction['xy'],float)
    peak = np.asarray(prediction['heatmap_peak'],float)
    if xy.shape!=(2,17,2) or peak.shape!=(2,17) or not np.isfinite(xy).all() or not np.isfinite(peak).all():
        raise ValueError('Finite paired COCO17 output required')
    use = (peak>0)&(xy[:,:,0]>=0)&(xy[:,:,0]<640)&(xy[:,:,1]>=0)&(xy[:,:,1]<360)
    return xy,use


def diagnostics(prediction,people):
    xy,use = decoded(prediction)
    source = [points(p,17) for p in people]
    anchor_rows = []
    chain_rows = []
    for slot in (0,1):
        own,ov = source[slot]
        other,rv = source[1-slot]
        common = [j for j in TORSO if ov[j] and rv[j] and use[slot,j]]
        row = dict(slot=slot,own_px=None,rival_px=None,prefers_own_with_margin=None,physical_owner_verified=False)
        if any(j in (5,6) for j in common) and any(j in (11,12) for j in common):
            own_d = float(np.linalg.norm(xy[slot,common]-own[common],axis=1).mean())
            rival_d = float(np.linalg.norm(xy[slot,common]-other[common],axis=1).mean())
            row.update(own_px=own_d,rival_px=rival_d,prefers_own_with_margin=rival_d-own_d>=8)
        anchor_rows.append(row)
        scale = torso(people[slot])
        tolerance = None if scale is None else max(8.,.2*scale['scale'])
        for side,hip,knee,ankle in (('left',11,13,15),('right',12,14,16)):
            reason = 'missing_current_or_predicted_chain'
            distance = None
            agrees = False
            if tolerance is not None and all(ov[j] and use[slot,j] for j in (hip,knee,ankle)):
                # The hip is a prompt: knee/ankle response remains the withheld body-part diagnostic.
                distance = float(max(np.linalg.norm(xy[slot,j]-own[j]) for j in (knee,ankle)))
                agrees = distance<=tolerance
                reason = 'current_knee_ankle_agreement_not_accuracy' if agrees else 'current_knee_ankle_disagreement'
            chain_rows.append(dict(slot=slot,side_unverified=side,knee_ankle_max_distance_px=distance,
                                   tolerance_px=tolerance,agrees_with_current_rtmo=bool(agrees),reason=reason,
                                   anatomical_visibility_verified=False,measurement_eligible=False))
    joint_distances = []
    for j in (13,14,15,16):
        if use[:,j].all():
            joint_distances.append(float(np.linalg.norm(xy[0,j]-xy[1,j])))
    return dict(upper_anchor_rows=anchor_rows,source_chain_rows=chain_rows,
          lower_pair_distances_px=joint_distances,
          lower_pair_mean_distance_px=None if not joint_distances else float(np.mean(joint_distances)),
          same_named_lower_within_6px=sum(d<6 for d in joint_distances),
          lower_predicted_in_frame_count=int(use[:,13:17].sum()),independent_accuracy=None)


def paired_comparison(predictions):
    if set(predictions)!=set(ARMS):
        raise ValueError('Three identical-image condition arms required')
    blank,bv = decoded(predictions['blank'])
    own,ov = decoded(predictions['own_torso'])
    swapped,sv = decoded(predictions['swapped_torso'])
    indices = [j for j in (13,14,15,16) if ov[:,j].all() and sv[:,j].all()]
    response = [float(np.linalg.norm(own[s,j]-swapped[s,j])) for s in (0,1) for j in indices]
    return dict(blank_repeated_slot_max_difference_px=float(np.abs(blank[0]-blank[1]).max()),
                swapped_vs_reversed_own_max_difference_px=float(np.abs(swapped-own[::-1]).max()),
                own_vs_swapped_lower_mean_change_px=None if not response else float(np.mean(response)),
                condition_responsiveness_not_identity_accuracy=True,physical_identity_verified=False)
