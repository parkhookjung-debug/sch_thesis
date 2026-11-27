"""Post-hoc sparse point membership and control contrasts, not mask IoU accuracy."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_instance_masks_probe_v70 import check,stage_rows
from heel_instance_masks_v70 import CONDITIONS


def point_membership(masks,points,mapping):
    masks=np.asarray(masks)
    if masks.shape!=(2,360,640) or masks.dtype!=np.uint8 or not set(np.unique(masks))<={0,1}:
        raise ValueError('Two native binary masks required')
    if mapping is not None and (set(mapping)!={0,1} or set(mapping.values())!={'A','B'}):
        raise ValueError('Fixed bijective evaluation mapping required')
    inverse={v:k for k,v in mapping.items()} if mapping is not None else None
    result=[]
    for point in points:
        xy=np.asarray(point['xy'],float)
        if xy.shape!=(2,) or not np.isfinite(xy).all() or not 0<=xy[0]<640 or not 0<=xy[1]<360 or point['owner'] not in ('A','B'):
            raise ValueError('Visible in-image reference point required')
        x,y=np.floor(xy).astype(int)
        if inverse is None: state='unmapped'; own=other=None
        else:
            slot=inverse[point['owner']]; own=bool(masks[slot,y,x]); other=bool(masks[1-slot,y,x])
            state='both' if own and other else 'own_only' if own else 'rival_only' if other else 'neither'
        result.append(dict(owner=point['owner'],kind=point['kind'],xy=point['xy'],
            state=state,own_mask=own,rival_mask=other,coordinate_lookup='floor_native_pixel'))
    return result


def diagnose(out):
    plan=check(out); seg=stage_rows(out,plan,'segment'); pose=stage_rows(out,plan,'pose')
    protected={n:sha(out/n) for n in ('plan.json','prediction_receipt.json','predictions.json',
        'summary.json','scored_frames.json','result_receipt.json')}
    rows=read(out/'scored_frames.json'); mask_counts={n:Counter() for n in CONDITIONS}; membership=[]; masks=[]; inputs=[]; contrasts=[]
    changes={}
    for r in rows:
        key=r['frame']['key']
        for n,s in seg[key]['conditions'].items():
            mask=np.load(out/'segment'/s['mask'],allow_pickle=False)
            masks.append(dict(frame=key,condition=n,area_px=s['diagnostics']['area_px'],
                pair_iou=s['diagnostics']['pair_iou'],sam_scores=s['sam_scores'],prompts=s['prompts']))
            if r['reference']['owner_reference_eligible']:
                mapping={int(k):v for k,v in r['fixed_mapping'].items()} if r['fixed_mapping'] is not None else None
                points=point_membership(mask,r['reference']['points'],mapping)
                mask_counts[n].update(p['state'] for p in points)
                membership.append(dict(frame=key,condition=n,points=points))
            if pose[key]['variants'][n] is not None:
                src=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/heel_mask_candidates_v69/cache')/(key+'_no_mask_inputs.npy')
                original=np.load(src,allow_pickle=False); actual=np.load(out/'pose'/(key+'_'+n+'_inputs.npy'),allow_pickle=False)
                delta=np.abs(actual-original)
                inputs.append(dict(frame=key,condition=n,unmasked_input_sha256=sha(src),
                    changed_values=int(np.count_nonzero(delta)),mean_abs_normalized_delta=float(delta.mean())))
        if r['reference']['owner_reference_eligible']:
            for radius,field in ((10,'owner'),(20,'owner20')):
                for baseline in ('input_rtmw','maskpose_no_mask','appearance_history_025','pmpose_upper','pmpose_no_mask'):
                    old={x['reference'] for x in r['methods'][baseline][field]['matches']}
                    new={x['reference'] for x in r['methods']['pmpose_upper_negative'][field]['matches']}
                    name=f'{baseline}_{radius}px'; changes.setdefault(name,Counter()).update(gained=len(new-old),lost=len(old-new))
                    contrasts.append(dict(frame=key,radius_px=radius,baseline=baseline,candidate='pmpose_upper_negative',
                        gained=sorted(new-old),lost=sorted(old-new)))
    if any(sha(out/n)!=h for n,h in protected.items()): raise ValueError('Diagnostic changed frozen results')
    result=dict(schema='heel-instance-mask-posthoc-v70',sparse_mask_membership={n:dict(c) for n,c in mask_counts.items()},
        membership=membership,mask_diagnostics=masks,actual_input_changes=inputs,owner_contrasts=contrasts,
        contrast_totals={n:dict(c) for n,c in changes.items()},protected_outputs=protected,
        diagnostic_code_sha256=sha(Path(__file__)),posthoc=True,used_for_predictions=False,
        thresholds_changed=False,mask_segmentation_iou_accuracy=None,training_steps=0,annotation_writes=0,
        model_promoted=False,independent_test=False,
        interpretation='Membership at 10 sparse, provisional visible joint points with fixed owner mapping; not whole-mask quality or general accuracy')
    write(out/'diagnostic.json',result)
    print(dict(sparse_membership=result['sparse_mask_membership'],contrasts=result['contrast_totals'],model_promoted=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True)
    diagnose(p.parse_args().output)
