"""Independent artifact/input audit and descriptive report; never supplies joint GT."""
import argparse
import hashlib
import importlib.metadata
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from recovery_probe import atomic_json, digest, read
from two_only_refine import image, validate_dependency, ARMS as PMPOSE_ARMS
from buctd_core import BASE_ARMS, WEIGHTS, condition_points, prepare_inputs, vendor_api
from buctd_experiment import diagnosis, source_contract, EDGES
from buctd_orientation import prepare_upright, torso_rotation, SETTINGS as UPRIGHT


def require(test, message):
    if not test:
        raise ValueError(message)


def verified_rows(folder):
    cp = read(folder/'checkpoint.json')
    require(cp['status']=='complete' and cp['completed']==list(range(42)), 'Incomplete frame prefix')
    require(not (folder/'.running.lock').exists(), 'Run still active')
    for n, sha in cp['files'].items():
        require(digest(folder/n)==sha, 'Changed artifact: '+n)
    return cp, [read(folder/f'frame_{i:03d}.json') for i in range(42)]


def verify_prediction(pred, task, expected_xy, expected_valid, inputs):
    xy = np.asarray(pred['xy'])
    peak = np.asarray(pred['heatmap_peak'])
    require(xy.shape==(2,17,2) and np.isfinite(xy).all(), 'Invalid prediction coordinates')
    require(peak.shape in ((2,17),(2,17,1)) and np.isfinite(peak).all(), 'Invalid heatmap peaks')
    require(pred['model_forwards']==2 and pred['model_seconds']>0, 'Invalid inference receipt')
    require(pred.get('identity_verified') is False and pred.get('measurement_eligible') is False,
            'Prediction incorrectly promoted to verified measurement')
    require(pred.get('independent_accuracy') is None and pred.get('risk_warning') is None,
            'Unsupported accuracy/risk claim')
    require(pred['heatmap_peak_is_probability'] is False, 'Uncalibrated peak called probability')
    require(np.array_equal(pred['condition_xy'], expected_xy), 'Condition coordinates changed')
    require(np.array_equal(pred['condition_valid'], expected_valid), 'Condition selection changed')
    require(pred['diagnostics']==diagnosis(pred,task), 'Changed descriptive diagnostics')
    hashes = lambda a: [hashlib.sha256(x.tobytes()).hexdigest() for x in a]
    require(pred['rgb_tensor_sha256']==hashes(inputs[0][:,:3]), 'RGB tensor not reproducible')
    require(pred['condition_tensor_sha256']==hashes(inputs[0][:,3:]), 'Condition tensor not reproducible')
    require(pred['input_sha256']==hashes(inputs[0]), 'Changed complete input')


def summarize(predictions, task_indices, clip, model_time=True):
    values = [(p,t) for p, t in zip(predictions,task_indices) if t['clip']==clip]
    require(len(values)==19, 'Wrong eligible observations per clip')
    d = [diagnosis(p,t) for p,t in values]
    result = dict(observations=len(values), target_slots=2*len(values), lower_coordinates=8*len(values),
        knee_near_predicted_head=sum(x['knee_within_20px_predicted_head'] for x in d),
        near_same_named_lower=sum(x['near_same_named_lower'] for x in d),
        in_image_lower=sum(x['in_image_lower'] for x in d),
        median_own_upper_px=float(np.median([v for x in d for v in x['upper_own_px']])),
        own_upper_preference=sum(x['own_upper_preference'] for x in d), independent_accuracy=None)
    if model_time:
        result['median_gpu_model_seconds']=float(np.median([
            p.get('total_model_seconds',p['model_seconds']) for p,_ in values]))
    return result


def review_image(rgb, task, predictions):
    # Separate rows prevent a clean-looking merged skeleton from hiding ownership errors.
    sheet = Image.new('RGB',(640*len(predictions),812),'white')
    draw = ImageDraw.Draw(sheet)
    for col,(label,p) in enumerate(predictions.items()):
        xy = np.asarray(p['xy'])
        for r in range(2):
            canvas = rgb.copy()
            color = (20,180,255) if r==0 else (255,50,40)
            for a,b in EDGES:
                if all(0<=xy[r,j,0]<640 and 0<=xy[r,j,1]<360 for j in (a,b)):
                    cv2.line(canvas,tuple(xy[r,a].round().astype(int)),tuple(xy[r,b].round().astype(int)),color,2)
            for j in range(11,17):
                if 0<=xy[r,j,0]<640 and 0<=xy[r,j,1]<360:
                    pos=tuple(xy[r,j].round().astype(int))
                    cv2.circle(canvas,pos,4,(255,240,0),-1)
                    cv2.putText(canvas,str(j),pos,cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
            x,y=640*col,406*r
            draw.text((x+8,y+5),f"{task['clip']} f{task['frame']} T{task['slots'][r]['track_id']} / {label}",fill='black')
            draw.text((x+8,y+21),'Candidates only; joint ownership still unverified',fill='black')
            sheet.paste(Image.fromarray(canvas),(x,y+40))
    return sheet


def run(args):
    packet, source = source_contract(args)
    require(read(args.compare/'source_contract.json')==source, 'Changed comparison source')
    tasks=packet['tasks']
    eligible=[t for t in tasks if t['slots']]
    require(len(tasks)==42 and len(eligible)==38, 'Changed two-only sample')
    aggregate={}
    receipts={}
    calls=0
    records={}
    for arch in WEIGHTS:
        api=vendor_api(args.vendor,args.runtime,arch)
        for mode,root in (('original',args.compare),('upright',args.upright)):
            cp,rows=verified_rows(root/arch)
            prov=cp['provenance']
            require(prov['source']==source and prov['architecture']==arch,'Changed model/source provenance')
            for n,version in prov['packages'].items():
                require(importlib.metadata.version(n)==version,'Changed inference package: '+n)
            if mode=='upright':
                require(prov['settings']==UPRIGHT,'Changed orientation settings')
                for n,sha in prov['code'].items():
                    require(digest(Path(__file__).with_name(n))==sha,'Changed orientation code')
            for n,sha in prov['runtime_python'].items():
                require(digest(args.runtime/n)==sha,'Changed runtime source')
            weight=args.models/WEIGHTS[arch][0]
            require(weight.stat().st_size==WEIGHTS[arch][2] and digest(weight)==prov['model_sha256'],
                    'Changed verified official weights')
            key=arch+'/'+mode
            receipts[key]=dict(checkpoint_sha256=digest(root/arch/'checkpoint.json'),
                model_sha256=prov['model_sha256'],actual_model_forwards=0)
            records[key]=rows
            arms=list(BASE_ARMS)+(['rtmo_iter3'] if arch=='coam' else []) if mode=='original' else UPRIGHT['arms']
            for i,(row,task) in enumerate(zip(rows,tasks)):
                require(row['index']==i and row['frame']==task['frame'] and row['clip']==task['clip'], 'Frame mismatch')
                require(row['image_sha256']==task['image_sha256'], 'Wrong current RGB')
                require(row['boxes']==[s['detector_box'] for s in task['slots']], 'Box mismatch')
                require(row['track_ids']==[s['track_id'] for s in task['slots']], 'Target slot mismatch')
                require(row['identity_verified'] is False and row['measurement_eligible'] is False
                        and row['independent_accuracy'] is None and row['risk_warning'] is None,'Unverified row promoted')
                if not task['slots']:
                    require(row['conditions']=={} and row['status']=='no_current_pair_withheld', 'Initial pair fabricated')
                    require(row.get('actual_model_forwards',0)==0,'Inference without pair')
                    continue
                require(set(row['conditions'])==set(arms),'Changed experiment arms')
                rgb=cv2.cvtColor(image(task),cv2.COLOR_BGR2RGB)
                pmpose=read(args.source/'baseline'/f'frame_{i:03d}.json')['conditions']['no_mask']
                axes=[torso_rotation(s['current_rtmo']) for s in task['slots']]
                if mode=='upright':
                    require(row['rotations']==[list(a) for a in axes], 'Axis not current-frame reproducible')
                for arm in arms:
                    if arm=='rtmo_iter3':
                        previous=row['conditions']['rtmo_all']
                        pred=row['conditions'][arm]
                        require(len(pred['iterations'])==2 and pred['total_model_forwards']==6,'Iteration budget changed')
                        for step in pred['iterations']:
                            xy=np.asarray(previous['xy'])
                            peaks=np.asarray(previous['heatmap_peak'])
                            valid=(peaks>0)&(xy[...,0]>=0)&(xy[...,0]<640)&(xy[...,1]>=0)&(xy[...,1]<360)
                            inp=prepare_inputs(rgb,np.asarray(row['boxes']),xy,valid,api,arch)
                            verify_prediction(step,task,xy,valid,inp)
                            previous=step
                        require(all(pred[n]==previous[n] for n in previous),'Iteration output not final step')
                        expected_time=row['conditions']['rtmo_all']['model_seconds']+sum(p['model_seconds'] for p in pred['iterations'])
                        require(pred['total_model_seconds']==expected_time,'Iteration timing excludes passes')
                    else:
                        base=arm.removesuffix('_upright')
                        xy,valid=condition_points(task,base,pmpose)
                        pred=row['conditions'][arm]
                        if mode=='upright':
                            inp,_=prepare_upright(rgb,np.asarray(row['boxes']),xy,valid,[a[0] for a in axes],api)
                            require(np.array_equal(pred['crop_centers'],inp[1]) and np.array_equal(pred['crop_scales'],inp[2]),'Rotated geometry changed')
                        else:
                            inp=prepare_inputs(rgb,np.asarray(row['boxes']),xy,valid,api,arch)
                        verify_prediction(pred,task,xy,valid,inp)
                expected=10 if mode=='original' and arch=='coam' else (6 if mode=='original' else 4)
                require(row['actual_model_forwards']==expected,'Actual forward receipt differs')
                receipts[key]['actual_model_forwards']+=expected
            calls+=receipts[key]['actual_model_forwards']
            for arm in arms:
                vals=[(r['conditions'][arm],t) for r,t in zip(rows,tasks) if t['slots']]
                aggregate[arch+'/'+arm]={clip:summarize([p for p,_ in vals],[t for _,t in vals],clip)
                                        for clip in ('gym_seated','gym_inverted')}
    prior_masked_sha=validate_dependency(args.source/'masked')
    for arm in PMPOSE_ARMS:
        stage='baseline' if arm=='no_mask' else 'masked'
        vals=[(read(args.source/stage/f'frame_{t["index"]:03d}.json')['conditions'][arm],t) for t in eligible]
        aggregate['prior_pmpose/'+arm]={clip:summarize([p for p,_ in vals],[t for _,t in vals],clip,False)
                                      for clip in ('gym_seated','gym_inverted')}
    require(calls==912 and len(aggregate)==14,'Unexpected experiment totals')
    result=dict(source_sha256=digest(args.compare/'source_contract.json'),selected_frames=42,eligible_pair_frames=38,
        clips=2,new_architectures=2,new_configurations=11,prior_pmpose_configurations=3,
        actual_batch_forwards=calls,batch_size=2,training_updates=0,independent_accuracy=None,
        clinical_warning_validated=False,default_pipeline_changed=False,receipts=receipts,descriptive=aggregate,
        prior_masked_checkpoint_sha256=prior_masked_sha,
        limits=['Two short correlated clip segments, not 42 independent trials',
                'Upper consistency uses RTMO predictions, not independent identity ground truth',
                'Knee-head proximity can occur in real grappling; it is not a labelled error rate',
                'Upright changes context/scale as well as orientation and uses unverified current hips',
                'GPU times exclude detection, tracking, preprocessing and I/O; prior PMPose is not comparable'])
    args.output.mkdir(parents=True,exist_ok=True)
    atomic_json(args.output/'audit.json',result)
    lines=['# CTD Comparison: Descriptive Diagnostics Only','',
           'No independent accuracy, injury recall or verified ownership is measured.','',
           '| Configuration | Seated knee/head flags / 76 | Inverted flags / 76 | Seated upper delta px | Inverted upper delta px |',
           '|---|---:|---:|---:|---:|']
    for arm,clips in aggregate.items():
        s,v=clips['gym_seated'],clips['gym_inverted']
        lines.append(f"| {arm} | {s['knee_near_predicted_head']} | {v['knee_near_predicted_head']} | {s['median_own_upper_px']:.2f} | {v['median_own_upper_px']:.2f} |")
    lines+=['','912 actual batch forwards; two people per batch; 11 new configurations, 2 architectures.',
            'Recomputed current RGB/condition tensor hashes for every pass. No model loaded by this audit.','',*result['limits']]
    (args.output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for i in (2,10,18,23,31,39):
        task=tasks[i]
        preds=dict(PMPose=read(args.source/'baseline'/f'frame_{i:03d}.json')['conditions']['no_mask'],
            preNet_PMPose=records['prenet/original'][i]['conditions']['pmpose_all'],
            preNet_upright=records['prenet/upright'][i]['conditions']['rtmo_all_upright'])
        review_image(cv2.cvtColor(image(task),cv2.COLOR_BGR2RGB),task,preds).save(args.output/f'review_{i:03d}.jpg',quality=95)
    atomic_json(args.output/'manifest.json',dict(code_sha256=digest(Path(__file__)),
        files={p.name:digest(p) for p in sorted(args.output.iterdir()) if p.name!='manifest.json' and p.is_file()}))
    print('Audit passed: 42 frames, 912 forwards, 14 configurations; all input tensors reproduced',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--source',type=Path,default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/two_only_refine_v1'))
    p.add_argument('--compare',type=Path,default=Path('output/buctd_compare_v2'))
    p.add_argument('--upright',type=Path,default=Path('output/buctd_upright_v1'))
    p.add_argument('--vendor',type=Path,default=Path('output/vendor_buctd_v1'))
    p.add_argument('--runtime',type=Path,default=Path('output/runtime_buctd_v1'))
    p.add_argument('--models',type=Path,default=Path('output/models_buctd_v1'))
    p.add_argument('--output',type=Path,default=Path('output/buctd_audit_v1'))
    run(p.parse_args())
