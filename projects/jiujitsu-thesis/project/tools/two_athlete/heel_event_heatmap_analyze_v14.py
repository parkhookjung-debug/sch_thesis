"""Offline mode diagnostics; repeatability is not anatomical accuracy."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_heatmap_infer_v14 import SOURCE
from heel_event_heatmap_v14 import modes,project,decode_pair,LOWER


def argmax_decode(h,affine):
    """Match official quarter-pixel decoder; inverse affine captured from vendor."""
    h=np.asarray(h)
    y,x=np.unravel_index(int(h.argmax()),h.shape)
    point=np.array([x,y],np.float32) if h.max()>0 else np.zeros(2,np.float32)
    px,py=map(int,point)
    if 1<px<h.shape[1]-1 and 1<py<h.shape[0]-1:
        point+=np.sign([h[py,px+1]-h[py,px-1],h[py+1,px]-h[py-1,px]])*np.float32(.25)
    return (np.asarray(affine)@np.r_[point,1.]).astype(np.float32).astype(float)


def analyze(phase):
    plan=read(phase/'plan.json');capture=read(phase/'capture_receipt.json')
    if capture['plan_sha256']!=sha(phase/'plan.json'):raise ValueError('Capture plan changed')
    results=[];stats=[]
    for arch in plan['architectures']:
        counts=Counter();repeat=0;max_repeat_delta=0.;official_error=0.;argmax_jumps=0;sets_changed=0
        for e in plan['tasks']:
            t=e['task'];p=phase/'maps'/arch/(t['key']+'.json');n=p.with_suffix('.npz');r=read(p)
            manifest=next(m for m in capture['maps'] if m['architecture']==arch and m['key']==t['key'])
            if sha(p)!=manifest['json_sha256'] or sha(n)!=manifest['npz_sha256'] or sha(n)!=r['npz_sha256']:
                raise ValueError('Map capture changed')
            with np.load(n,allow_pickle=False) as arrays:
                h=arrays['averaged'];affine=arrays['affines']
                decoded=decode_pair(h,affine)
                for d in decoded:
                    slot,j=d['slot'],d['joint'];counts[d['status']]+=1
                    xy=argmax_decode(h[slot,j],affine[slot])
                    official_error=max(official_error,float(np.abs(xy-r['prediction']['xy'][slot][j]).max()))
                    d['official_argmax_image_xy']=r['prediction']['xy'][slot][j]
                    # Numeric stress, not video augmentation or new model inference.
                    yy,xx=np.indices(h.shape[-2:]);noise=np.where((xx+yy)%2,1.,-1.)*1e-7
                    variants=[(h[slot,j]+noise).astype(np.float32),(h[slot,j]-noise).astype(np.float32)]
                    base_set={tuple(m['xy']) for m in d['regions']}
                    argmax_jumps+=int(any(np.linalg.norm(argmax_decode(v,affine[slot])-xy)>10 for v in variants))
                    sets_changed+=int(any({tuple(m['xy']) for m in modes(v)['regions']}!=base_set for v in variants))
            repeat+=int(r['prior_coordinate_repeat_exact'])
            max_repeat_delta=max(max_repeat_delta,r['prior_max_coordinate_delta_px'])
            results.append(dict(task=t,architecture=arch,lower=decoded,
                 map_sha256=sha(n),measurement_eligible=False,identity_verified=False))
        if official_error>1e-4:raise ValueError('Independent argmax diagnostic does not match official decoder')
        stats.append(dict(architecture=arch,frames=len(plan['tasks']),joint_candidates=sum(counts.values()),
              statuses=dict(sorted(counts.items())),prior_repeated_frames_exact=repeat,
              prior_max_coordinate_repeat_delta_px=max_repeat_delta,official_decode_max_error_px=official_error,
              numeric_stress_argmax_gt10px_joints=argmax_jumps,numeric_stress_region_set_changed_joints=sets_changed))
    audit=read(SOURCE/'numerical_audit/summary.json')
    numerical_path=SOURCE/'numerical_audit/raw_heatmaps_joint14.npz'
    if sha(numerical_path)!=plan['protected'][str(numerical_path)]:raise ValueError('Prior targeted maps changed')
    with np.load(numerical_path,allow_pickle=False) as arrays:h=arrays['averaged']
    with np.load(phase/'maps/prenet'/(audit['key']+'.npz'),allow_pickle=False) as arrays:affines=arrays['affines']
    numerical=[]
    yy,xx=np.indices(h.shape[-2:]);noise=np.where((xx+yy)%2,1.,-1.)*1e-7
    for slot in (0,1):
        variants=[]
        for sign in (-1,0,1):
            v=(h[slot]+noise*sign).astype(np.float32)
            variants.append(dict(checkerboard_amplitude=sign*1e-7,
                official_argmax_xy=argmax_decode(v,affines[slot]).tolist(),
                diagnostic=project(modes(v),affines[slot])))
        numerical.append(dict(slot=slot,variants=variants,
            same_region_sets_all_variants=len({tuple(tuple(x['xy']) for x in r['diagnostic']['regions']) for r in variants})==1))
    first=[r['variants'][1] for r in numerical]
    distance=float(np.linalg.norm(np.array(first[0]['official_argmax_xy'])-first[1]['official_argmax_xy']))
    if abs(distance-audit['decoded_slot_joint_difference_px'])>1e-3:raise ValueError('Exception geometry mismatch')
    numerical_summary=dict(source_case=audit['key'],joint=14,diagnostic_selected_after_v13_results=True,
        original_pair_argmax_separation_px=distance,slots=numerical,
        no_unique_coordinate_all_variants=all(r['diagnostic']['selected_image_xy'] is None for s in numerical for r in s['variants']),
        retained_sets_consistent=all(r['same_region_sets_all_variants'] for r in numerical))
    folder=phase/'analysis';folder.mkdir(exist_ok=True)
    write(folder/'samples.json',results)
    write(folder/'summary.json',dict(architectures=stats,numerical_exception=numerical_summary,
        full_pair_maps=len(results),actual_new_model_forwards=capture['actual_original_forwards'],
        training_steps=0,new_videos=0,independent_accuracy=None,production_alerts=0,primary_promoted=False,
        inference_code_sealed_before_new_maps=True,analysis_code_sha256=sha(Path(__file__)),
        region_policy_is_uncalibrated_heuristic=True))
    write(folder/'receipt.json',dict(files={n:sha(folder/n) for n in ('samples.json','summary.json')}))
    print(stats)
    print(dict(exception_withheld=numerical_summary['no_unique_coordinate_all_variants'],
               retained_sets_consistent=numerical_summary['retained_sets_consistent']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);analyze(p.parse_args().phase)
