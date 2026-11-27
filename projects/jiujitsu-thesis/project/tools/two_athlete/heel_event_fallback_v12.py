"""Baseline-first current-image fallback; auxiliary observations never imply shared IDs."""
import copy
from heel_event_body_v8 import points, relations
from heel_event_pair_v9 import guard_ownership
from heel_event_flow_v11 import body_context

SETTINGS = dict(primary='baseline_v9_preserved',fallback='v11_current_image_roi_pair_only',
                thresholds_changed=False,joint_fusion=False,force_two=False,
                supplementary_ids_shared_with_primary=False,auxiliary_velocity_enabled=False,
                independently_validated=False,post_v11_design=True,training_steps=0)


def choose(baseline, candidate):
    task = baseline['task']
    if baseline['selection']['selected_indices'] is not None:
        if len(baseline['selected_people'])!=2 or baseline['wholebody'] is None or len(baseline['wholebody'])!=2:
            raise ValueError('Selected baseline pair contract')
        return dict(scope='baseline_preserved',task=copy.deepcopy(task),
                    selection=copy.deepcopy(baseline['selection']),
                    selected_people=copy.deepcopy(baseline['selected_people']),wholebody=copy.deepcopy(baseline['wholebody']),
                    selected_indices_namespace='native_retained_indices',physical_identity_verified=False)
    unknown = dict(scope='unknown',task=copy.deepcopy(task),selection=copy.deepcopy(baseline['selection']),
                   selected_people=[],wholebody=None,selected_indices_namespace='none',physical_identity_verified=False)
    if candidate is None:
        return unknown
    if candidate['task']!=task:
        raise ValueError('Fallback must belong to the same current frame and availability time')
    if candidate.get('transported_measurements',0)!=0:
        raise ValueError('Transported coordinates cannot be fallback observations')
    tracking = candidate['tracking']
    if not tracking['complete_pair']:
        return unknown
    people,whole,origins = tracking['pair_people'],candidate['wholebody'],tracking['origins']
    if len(people)!=2 or whole is None or len(whole)!=2 or len(origins)!=2:
        raise ValueError('Current pair requires two observed poses and wholebody crops')
    if any(o is None or o['scope'] not in ('native','roi') for o in origins):
        raise ValueError('Unknown current-image observation scope')
    if not any(o['scope']=='roi' for o in origins):
        return unknown
    for p in people:
        if p.get('search_only') or p.get('imputed_measurement'):
            raise ValueError('Search/imputed pose cannot become fallback observation')
        points(p,17)
    for p in whole:
        if p.get('search_only') or p.get('imputed_measurement'):
            raise ValueError('Search/imputed wholebody cannot become measurement input')
        points(p,133)
    return dict(scope='current_roi_fallback',task=copy.deepcopy(task),
                selection=dict(status='supplementary_current_roi_pair_unverified',selected_indices=[0,1],
                               force_two=False,physical_pair_verified=False),
                selected_people=copy.deepcopy(people),wholebody=copy.deepcopy(whole),
                origins=copy.deepcopy(origins),source_tracking_continued=tracking['continued'],
                selected_indices_namespace='supplementary_pair_order_not_native_indices',
                physical_identity_verified=False)


def supplementary_geometry(selection, candidate):
    if selection['scope']!='current_roi_fallback':
        return None
    task = selection['task']
    # Isolate IDs at this frame: source continuity is not a bridge into the primary stream.
    tracking = dict(candidate['tracking'],pair_people=selection['selected_people'],generation=0,continued=False)
    body = body_context(tracking,task['frame_time_s'])
    stream = 'aux_v12/'+task['case']+'/'+task['key']
    fine = relations(body,selection['selected_people'],selection['wholebody'],stream)
    guard = guard_ownership(fine['measurements'],selection['selected_people'],selection['wholebody'],[0,1],body['torso_scale_px'])
    for m in guard['measurements']:
        m['projected_velocity'] = None
    return dict(body=body,selection_only=fine,guarded=guard,id_scope=stream,
                shares_primary_ids=False,cross_frame_velocity_enabled=False,
                physical_identity_verified=False,physical_contact_verified=False,notifications=[])


def preserve_primary(primary_row, supplementary):
    return dict(primary=copy.deepcopy(primary_row),supplementary=copy.deepcopy(supplementary),
                primary_state_modified=False,ids_merged=False,notifications=[])
