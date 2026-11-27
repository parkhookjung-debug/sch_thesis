"""PMPose -> SAM-pose2seg -> MaskPose bounded probe; labels only after sealing."""
import argparse
import copy
from collections import Counter
import os
from pathlib import Path
import sys
import time
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_hook_rgb_probe_v1 import save_array
from heel_instance_masks_v70 import SETTINGS,CONDITIONS,METHODS,prompt_pair,mask_diagnostics,combine
from maskpose_probe import MODEL_HASH as MASK_SHA
from pmpose_probe import MODEL_HASH as PM_SHA
from pose_mask_refine import SAM_HASH

ROOT=Path('D:/Assign/JIUJITSU'); BASE=ROOT/'data/derived/two_athlete'
CODE=('heel_instance_masks_v70.py','heel_instance_masks_probe_v70.py','test_heel_instance_masks_v70.py',
      'heel_mask_candidates_v69.py','maskpose_probe.py','pmpose_probe.py','pose_mask_refine.py',
      'lower_owner_evaluate_v16.py','heel_setup_geometry_probe_v1.py','heel_hook_rgb_probe_v1.py')


def check(out):
    p=read(out/'plan.json')
    if p['settings']!=SETTINGS or p['methods']!=list(METHODS): raise ValueError('Sealed method differs')
    for name,h in p['protected'].items():
        if sha(Path(name))!=h: raise ValueError('Protected source changed: '+name)
    for name,h in p['code'].items():
        if sha(Path(__file__).with_name(name))!=h: raise ValueError('Sealed code changed')
    return p


def prepare(out):
    prior=BASE/'heel_mask_candidates_v69'; old=read(prior/'plan.json')
    protected=dict(old['protected']); receipt=prior/'deployment_receipt.json'
    for n,h in read(receipt)['copied'].items(): protected[str(ROOT/n)]=h
    protected[str(receipt)]=sha(receipt)
    models={}
    for key,name,h in (('maskpose','MaskPose-s-1.1.0.pth',MASK_SHA),('pmpose','PMPose-s-1.0.0.pth',PM_SHA),('sam','SAM-pose2seg_hiera_b+.pt',SAM_HASH)):
        path=BASE/'models'/name
        if sha(path)!=h: raise ValueError('Pinned model differs: '+name)
        models[key]=str(path); protected[str(path)]=h
    dependencies=BASE/'runtime/sam_pose2seg_v1'
    for path in dependencies.rglob('*'):
        if path.is_file() and path.suffix in ('.py','.yaml','.yml','.json','.pyd','.dll'):
            protected[str(path)]=sha(path)
    stage=Path(__file__).resolve().parent
    for name in ('heel_instance_masks_v70','heel_instance_masks_v70_r1'):
        for path in (stage/'output'/name).rglob('*'):
            if path.is_file(): protected[str(path)]=sha(path)
    reuse=stage/'output/heel_instance_masks_v70_r1'
    reused=read(reuse/'pmpose_receipt.json')
    if reused['plan_sha256']!=sha(reuse/'plan.json'): raise ValueError('PMPose reuse plan differs')
    for name,h in read(reuse/'plan.json')['code'].items():
        if sha(reuse/'code_snapshot'/name)!=h: raise ValueError('Original PMPose protocol code differs')
    original={r['frame']['key']:r['methods'] for r in read(prior/'predictions.json')}
    tasks=[]
    for t in old['tasks']:
        key=t['frame']['key']; r=original[key]
        tasks.append(dict(frame=t['frame'],image=t['image'],people=t['people'],boxes=t['boxes'],
            old_methods=dict(input_rtmw=r['input_rtmw'],maskpose_no_mask=r['no_mask'],appearance_history_025=r['appearance_history_025'])))
    out.mkdir(parents=True,exist_ok=True)
    write(out/'plan.json',dict(settings=SETTINGS,methods=list(METHODS),tasks=tasks,protected=protected,
        models=models,vendor=old['vendor'],dependencies=str(dependencies),reuse_pmpose=str(reuse),
        code={n:sha(Path(__file__).with_name(n)) for n in CODE},reference_revision=old['reference_revision'],
        human_points_in_prediction_inputs=False,labels_seen_in_prior_phases=True,independent_test=False,
        training_steps=0,model_promoted=False,sources=['https://arxiv.org/abs/2601.08982',
            'https://arxiv.org/abs/2601.15200','https://github.com/MiraPurkrabek/BBoxMaskPose']))
    check(out); print(dict(prepared=True,frames=len(tasks),pair_frames=sum(bool(t['people']) for t in tasks),conditions=len(CONDITIONS)),flush=True)


def cpu_model(plan,name):
    import torch
    np.random.seed(0); torch.manual_seed(0); torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    sys.path.insert(0,plan['vendor'])
    import mmpose
    if not Path(mmpose.__file__).resolve().is_relative_to(Path(plan['vendor']).resolve()): raise ValueError('Non-vendor mmpose imported')
    if name=='pmpose':
        from pmpose_probe import load_pmpose
        model=load_pmpose(Path(plan['vendor']),Path(plan['models'][name]))
    else:
        from maskpose_probe import load_model
        model=load_model(Path(plan['vendor']),Path(plan['models'][name]))
    if not model.cfg.model.test_cfg.flip_test: raise ValueError('Official flip test required')
    return model,copy.deepcopy(model.cfg.test_dataloader.dataset.pipeline)


def native_bgr(t):
    import cv2
    image=cv2.imdecode(np.fromfile(t['image'],np.uint8),cv2.IMREAD_COLOR)
    if image is None or image.shape!=(360,640,3): raise ValueError('Native RGB shape differs')
    return image


def stage_rows(out,plan,stage):
    receipt=read(out/(stage+'_receipt.json'))
    if receipt['plan_sha256']!=sha(out/'plan.json') or set(receipt['cache'])!={t['frame']['key']+'.json' for t in plan['tasks']}:
        raise ValueError('Stage incomplete or mismatched')
    result={}
    for t in plan['tasks']:
        name=t['frame']['key']+'.json'; path=out/stage/name
        if sha(path)!=receipt['cache'][name]: raise ValueError('Stage result changed')
        r=read(path)
        if r['task']!=t or r['plan_sha256']!=sha(out/'plan.json'): raise ValueError('Stage task differs')
        for n,h in r.get('arrays',{}).items():
            if sha(out/stage/n)!=h: raise ValueError('Stage array changed')
        result[t['frame']['key']]=r
    return result


def finish_stage(out,plan,stage,extra):
    write(out/(stage+'_receipt.json'),dict(plan_sha256=sha(out/'plan.json'),
        cache={t['frame']['key']+'.json':sha(out/stage/(t['frame']['key']+'.json')) for t in plan['tasks']},
        training_steps=0,annotation_writes=0,**extra))


def pmpose(out):
    plan=check(out); folder=out/'pmpose'; folder.mkdir(exist_ok=True); model=None; new=0
    for t in plan['tasks']:
        key=t['frame']['key']; path=folder/(key+'.json')
        if not path.exists() and plan.get('reuse_pmpose'):
            source=Path(plan['reuse_pmpose']); previous=read(source/'pmpose_receipt.json')
            old=read(source/'pmpose'/(key+'.json'))
            if sha(source/'pmpose'/(key+'.json'))!=previous['cache'][key+'.json'] or old['task']!=t:
                raise ValueError('Original PMPose cached task differs')
            if old['plan_sha256']!=sha(source/'plan.json'): raise ValueError('Original PMPose cache plan differs')
            for name,h in old['arrays'].items():
                if sha(source/'pmpose'/name)!=h: raise ValueError('Original PMPose input changed')
                save_array(folder/name,np.load(source/'pmpose'/name,allow_pickle=False))
            old['plan_sha256']=sha(out/'plan.json')
            old['reused_record']=dict(path=str(source/'pmpose'/(key+'.json')),sha256=sha(source/'pmpose'/(key+'.json')))
            write(path,old)
        if not path.exists():
            poses=[]; arrays={}; repeat=None; elapsed=0.
            if t['people']:
                import torch
                if model is None:
                    model,pipeline=cpu_model(plan,'pmpose')
                    model.cfg.test_dataloader.dataset.pipeline=[p for p in pipeline if p['type']!='MaskBackground']
                    write(out/'pmpose_runtime.json',dict(torch=torch.__version__,numpy=np.__version__,device='cpu',flip_test=True,strict_weights=True,training_steps=0))
                from mmpose.apis import inference_topdown
                from pmpose_probe import extract_predictions
                capture=[]; hook=model.data_preprocessor.register_forward_hook(lambda module,args,r:capture.append(r['inputs'].detach().cpu().numpy().copy()))
                try:
                    bgr=native_bgr(t); start=time.perf_counter()
                    with torch.inference_mode(): result=inference_topdown(model,bgr,bboxes=np.asarray(t['boxes'],np.float32),masks=None)
                    elapsed=time.perf_counter()-start; new+=2; xy,fields=extract_predictions(result)
                    if len(capture)!=1 or capture[0].shape!=(2,3,256,192): raise ValueError('Actual PMPose input differs')
                    actual=capture[0].copy(); name=key+'_inputs.npy'; save_array(folder/name,actual); arrays[name]=sha(folder/name)
                    poses=[dict(xy=x.tolist(),scores=fields['keypoint_scores'][i].tolist(),
                        visibility=fields['keypoints_visible'][i].tolist(),presence=fields['keypoints_probs'][i].tolist()) for i,x in enumerate(xy)]
                    if key==plan['tasks'][0]['frame']['key']:
                        capture.clear()
                        with torch.inference_mode(): other=inference_topdown(model,bgr,bboxes=np.asarray(t['boxes'],np.float32),masks=None)
                        rxy,rf=extract_predictions(other); new+=2
                        if not np.array_equal(xy,rxy) or any(not np.array_equal(fields[n],rf[n]) for n in fields) or len(capture)!=1 or not np.array_equal(actual,capture[0]):
                            raise ValueError('Repeated PMPose differs')
                        repeat=dict(pose_examples=2,exact_xy=True,exact_probability_fields=True,exact_inputs=True)
                finally: hook.remove()
            write(path,dict(task=t,plan_sha256=sha(out/'plan.json'),poses=poses,arrays=arrays,repeat=repeat,elapsed_s=elapsed))
        r=read(path)
        if r['task']!=t or r['plan_sha256']!=sha(out/'plan.json') or bool(r['poses'])!=bool(t['people']): raise ValueError('PMPose cache differs')
        for n,h in r['arrays'].items():
            if sha(folder/n)!=h: raise ValueError('PMPose actual input changed')
        print(dict(frame=key,new_pose_examples_this_run=new),flush=True)
    finish_stage(out,plan,'pmpose',dict(original_pose_examples=2*sum(bool(t['people']) for t in plan['tasks']),repeat_pose_examples=2,flip_backbone_multiplier=2))
    print(dict(complete=True,new_pose_examples_this_run=new,training_steps=0),flush=True)


def segment(out):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    plan=check(out); pm=stage_rows(out,plan,'pmpose'); folder=out/'segment'; folder.mkdir(exist_ok=True)
    predictor=None; encoder=0; decoder=0
    for t in plan['tasks']:
        key=t['frame']['key']; path=folder/(key+'.json')
        if not path.exists():
            conditions={}; arrays={}; repeat=None; elapsed=0.
            if t['people']:
                import site
                site.addsitedir(plan['dependencies'])
                import torch
                from PIL import Image
                if predictor is None:
                    if not torch.cuda.is_available(): raise ValueError('Configured GPU required for new SAM inference')
                    torch.manual_seed(0); torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
                    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cudnn.benchmark=False
                    from pose_mask_refine import sam_predictor
                    predictor=sam_predictor(Path(plan['vendor']),Path(plan['models']['sam']))
                    write(out/'sam_runtime.json',dict(torch=torch.__version__,numpy=np.__version__,device=torch.cuda.get_device_name(),fp32=True,tf32=False,
                        actual_encoder_size=predictor._transforms.resolution,strict_weights=True,multimask_output=False,max_hole_area=0,max_sprinkle_area=0,
                        dynamic_multimask_stability_fallback=True,training_steps=0))
                with Image.open(t['image']) as im: rgb=np.asarray(im.convert('RGB')).copy()
                if rgb.shape!=(360,640,3): raise ValueError('SAM native shape differs')
                start=time.perf_counter()
                with torch.inference_mode():
                    predictor.set_image(rgb); encoder+=1
                    for name in CONDITIONS:
                        prompts=prompt_pair(t['people'],pm[key]['poses'],name); masks=np.zeros((2,360,640),np.uint8); scores=[None,None]
                        for slot,p in enumerate(prompts):
                            if not p['valid']: continue
                            m,s,_=predictor.predict(point_coords=np.asarray(p['xy'],np.float32),point_labels=np.asarray(p['labels'],np.int32),box=None,multimask_output=False)
                            decoder+=1
                            if m.shape!=(1,360,640) or np.asarray(s).shape!=(1,) or not np.isfinite(s).all(): raise ValueError('Actual SAM mask output differs')
                            masks[slot]=m[0].astype(np.uint8); scores[slot]=float(s[0])
                        file=key+'_'+name+'.npy'; save_array(folder/file,masks); arrays[file]=sha(folder/file)
                        conditions[name]=dict(prompts=prompts,sam_scores=scores,diagnostics=mask_diagnostics(masks,prompts),mask=file)
                    if key==plan['tasks'][0]['frame']['key']:
                        predictor.set_image(rgb); encoder+=1; calls=0; error=0.
                        for name in CONDITIONS:
                            old=conditions[name]; actual=np.load(folder/old['mask'],allow_pickle=False)
                            for slot,p in enumerate(old['prompts']):
                                if not p['valid']: continue
                                m,s,_=predictor.predict(point_coords=np.asarray(p['xy'],np.float32),point_labels=np.asarray(p['labels'],np.int32),box=None,multimask_output=False)
                                decoder+=1; calls+=1; error=max(error,abs(float(s[0])-old['sam_scores'][slot]))
                                if not np.array_equal(m[0].astype(np.uint8),actual[slot]): raise ValueError('Repeated SAM binary mask differs')
                        if error>1e-5: raise ValueError('Repeated SAM score differs')
                        repeat=dict(encoder_examples=1,decoder_queries=calls,exact_masks=True,score_max_abs_error=error)
                elapsed=time.perf_counter()-start
            write(path,dict(task=t,plan_sha256=sha(out/'plan.json'),pmpose_record_sha256=sha(out/'pmpose'/(key+'.json')),
                conditions=conditions,arrays=arrays,repeat=repeat,elapsed_s=elapsed))
        r=read(path)
        if r['task']!=t or r['plan_sha256']!=sha(out/'plan.json') or r['pmpose_record_sha256']!=sha(out/'pmpose'/(key+'.json')): raise ValueError('SAM cache identity differs')
        for name,row in r['conditions'].items():
            if row['prompts']!=prompt_pair(t['people'],pm[key]['poses'],name): raise ValueError('Automatic prompts changed')
            mask=np.load(folder/row['mask'],allow_pickle=False)
            if sha(folder/row['mask'])!=r['arrays'][row['mask']] or mask_diagnostics(mask,row['prompts'])!=row['diagnostics']: raise ValueError('Mask cache differs')
        if bool(r['conditions'])!=bool(t['people']) or (t['people'] and set(r['conditions'])!=set(CONDITIONS)): raise ValueError('Incomplete segmentation conditions')
        print(dict(frame=key,new_encoder_examples_this_run=encoder,new_decoder_queries_this_run=decoder,
            mask_pairs={n:p['diagnostics']['pose_available'] for n,p in r['conditions'].items()}),flush=True)
    all_rows=[read(folder/(t['frame']['key']+'.json')) for t in plan['tasks']]
    finish_stage(out,plan,'segment',dict(original_encoder_examples=sum(bool(t['people']) for t in plan['tasks']),
        original_decoder_queries=sum(sum(p['valid'] for p in c['prompts']) for r in all_rows for c in r['conditions'].values()),
        repeat_encoder_examples=sum((r['repeat'] or {}).get('encoder_examples',0) for r in all_rows),
        repeat_decoder_queries=sum((r['repeat'] or {}).get('decoder_queries',0) for r in all_rows)))
    print(dict(complete=True,new_encoder_examples_this_run=encoder,new_decoder_queries_this_run=decoder,training_steps=0),flush=True)


def pose(out):
    plan=check(out); segments=stage_rows(out,plan,'segment'); folder=out/'pose'; folder.mkdir(exist_ok=True)
    model=None; new=0; repeat_done=False
    for t in plan['tasks']:
        key=t['frame']['key']; path=folder/(key+'.json')
        if not path.exists():
            variants={}; arrays={}; repetition=None; elapsed={}
            if t['people']:
                for name in CONDITIONS:
                    seg=segments[key]['conditions'][name]
                    if not seg['diagnostics']['pose_available']:
                        variants[name]=None; continue
                    import torch
                    if model is None:
                        model,pipeline=cpu_model(plan,'maskpose')
                        for p in pipeline:
                            if p['type']=='MaskBackground': p.update(alpha=.25,prob=1.,erode_prob=0.,dilate_prob=0.,continue_on_failure=False)
                        model.cfg.test_dataloader.dataset.pipeline=pipeline
                        write(out/'maskpose_runtime.json',dict(torch=torch.__version__,numpy=np.__version__,device='cpu',strict_weights=True,flip_test=True,alpha=.25,training_steps=0))
                    from mmpose.apis import inference_topdown
                    from heel_mask_candidates_v69 import lower_points
                    capture=[]; hook=model.data_preprocessor.register_forward_hook(lambda module,args,r:capture.append(r['inputs'].detach().cpu().numpy().copy()))
                    try:
                        masks=np.load(out/'segment'/seg['mask'],allow_pickle=False); bgr=native_bgr(t); start=time.perf_counter()
                        with torch.inference_mode(): result=inference_topdown(model,bgr,bboxes=np.asarray(t['boxes'],np.float32),masks=masks)
                        elapsed[name]=time.perf_counter()-start; new+=2
                        xy=np.stack([p.pred_instances.keypoints[0] for p in result]); scores=np.stack([p.pred_instances.keypoint_scores[0] for p in result])
                        pair=[dict(xy=x.tolist(),scores=s.tolist()) for x,s in zip(xy,scores)]; lower_points(pair)
                        variants[name]=pair
                        if len(capture)!=1 or capture[0].shape!=(2,3,256,192) or not np.isfinite(capture[0]).all(): raise ValueError('Actual masked input differs')
                        actual=capture[0].copy(); file=key+'_'+name+'_inputs.npy'; save_array(folder/file,actual); arrays[file]=sha(folder/file)
                        if not repeat_done and not any(read(p).get('repeat') for p in folder.glob('*.json')):
                            capture.clear()
                            with torch.inference_mode(): repeated=inference_topdown(model,bgr,bboxes=np.asarray(t['boxes'],np.float32),masks=masks)
                            rxy=np.stack([p.pred_instances.keypoints[0] for p in repeated]); rs=np.stack([p.pred_instances.keypoint_scores[0] for p in repeated]); new+=2
                            if not np.array_equal(xy,rxy) or not np.array_equal(scores,rs) or len(capture)!=1 or not np.array_equal(actual,capture[0]): raise ValueError('Repeated masked pose differs')
                            repetition=dict(condition=name,pose_examples=2,exact_xy=True,exact_scores=True,exact_inputs=True); repeat_done=True
                    finally: hook.remove()
            write(path,dict(task=t,plan_sha256=sha(out/'plan.json'),segment_record_sha256=sha(out/'segment'/(key+'.json')),
                variants=variants,arrays=arrays,repeat=repetition,elapsed_s=elapsed))
        r=read(path)
        if r['task']!=t or r['plan_sha256']!=sha(out/'plan.json') or r['segment_record_sha256']!=sha(out/'segment'/(key+'.json')): raise ValueError('Pose cache differs')
        for name,h in r['arrays'].items():
            if sha(folder/name)!=h: raise ValueError('Actual input changed')
        if bool(r['variants'])!=bool(t['people']) or (t['people'] and set(r['variants'])!=set(CONDITIONS)): raise ValueError('Pose conditions incomplete')
        for name,pair in r['variants'].items():
            if (pair is not None)!=segments[key]['conditions'][name]['diagnostics']['pose_available']: raise ValueError('Missing mask substituted')
        print(dict(frame=key,new_pose_examples_this_run=new),flush=True)
    all_rows=[read(folder/(t['frame']['key']+'.json')) for t in plan['tasks']]
    finish_stage(out,plan,'pose',dict(original_pose_examples=2*sum(p is not None for r in all_rows for p in r['variants'].values()),
        repeat_pose_examples=sum((r['repeat'] or {}).get('pose_examples',0) for r in all_rows),flip_backbone_multiplier=2))
    print(dict(complete=True,new_pose_examples_this_run=new,training_steps=0),flush=True)


def predict(out):
    plan=check(out); pm=stage_rows(out,plan,'pmpose'); poses=stage_rows(out,plan,'pose'); rows=[]
    for t in plan['tasks']:
        key=t['frame']['key']; methods=combine(t['old_methods'],t['people'],poses[key]['variants'],pm[key]['poses'] or None)
        rows.append(dict(frame=t['frame'],image=t['image'],methods=methods))
    write(out/'predictions.json',rows)
    write(out/'prediction_receipt.json',dict(plan_sha256=sha(out/'plan.json'),predictions_sha256=sha(out/'predictions.json'),
        human_points_in_prediction_inputs=False,training_steps=0))


def score(out):
    from lower_owner_evaluate_v16 import evaluate
    plan=check(out); receipt=read(out/'prediction_receipt.json')
    if receipt['plan_sha256']!=sha(out/'plan.json') or receipt['predictions_sha256']!=sha(out/'predictions.json'): raise ValueError('Unsealed prediction')
    prior={r['frame']['key']:r for r in read(BASE/'heel_mask_candidates_v69/scored_frames.json')}
    stats={n:Counter() for n in METHODS}; rows=[]; changes={n:[] for n in METHODS}
    for r in read(out/'predictions.json'):
        old=prior[r['frame']['key']]; ref=old['reference']; eligible=ref['owner_reference_eligible']; mapping=old['fixed_mapping']
        mapping={int(k):v for k,v in mapping.items()} if mapping is not None else None
        results={}
        for name,pred in r['methods'].items():
            geometry=evaluate(ref['points'],pred,None,10.,False); geometry20=evaluate(ref['points'],pred,None,20.,False)
            owner=evaluate(ref['points'],pred,mapping,10.,True) if eligible else None
            owner20=evaluate(ref['points'],pred,mapping,20.,True) if eligible else None
            stats[name].update(dict(reference_points=len(ref['points']),position_hits_10px=geometry['hits'],position_hits_20px=geometry20['hits'],
                owner_reference_points=len(ref['points']) if eligible else 0,owner_hits_10px=owner['hits'] if eligible else 0,
                owner_hits_20px=owner20['hits'] if eligible else 0,candidates=len(pred)))
            results[name]=dict(predictions=pred,geometry=geometry,geometry20=geometry20,owner=owner,owner20=owner20)
            old_name={'input_rtmw':'input_rtmw','maskpose_no_mask':'no_mask','appearance_history_025':'appearance_history_025'}.get(name)
            if old_name and results[name]!=old['methods'][old_name]: raise ValueError('Reused baseline changed')
        if eligible:
            base={p['reference'] for p in results['input_rtmw']['owner']['matches']}
            for name in METHODS:
                current={p['reference'] for p in results[name]['owner']['matches']}
                changes[name].append(dict(frame=r['frame']['key'],gained=sorted(current-base),lost=sorted(base-current)))
        rows.append(dict(**{k:v for k,v in r.items() if k!='methods'},reference=ref,fixed_mapping=mapping,methods=results))
    summary=dict(methods={n:dict(v) for n,v in stats.items()},changes=changes,reference_revision=plan['reference_revision'],
        independent_test=False,whole_output_precision=None,model_promoted=False,training_steps=0,annotation_writes=0,clinical_results=None)
    write(out/'scored_frames.json',rows); write(out/'summary.json',summary); print(summary['methods'],flush=True)


def preview(out):
    from PIL import Image,ImageDraw
    plan=check(out); seg=stage_rows(out,plan,'segment'); rows=read(out/'predictions.json'); files={}
    for page in range(6):
        sheet=Image.new('RGB',(1944,864),'white'); d=ImageDraw.Draw(sheet)
        d.text((8,8),'Original vs SAM-pose2seg mask vs regenerated lower pose | colors NOT verified athlete IDs',fill='black')
        for i,r in enumerate(rows[page*2:page*2+2]):
            key=r['frame']['key']; top=32+416*i; d.text((8,top),key+' | primary display=pmpose_upper; not a best-case selector',fill='black')
            for col in range(3):
                with Image.open(r['image']) as im: rgb=np.asarray(im.convert('RGB')).copy()
                if col==1 and seg[key]['conditions']:
                    masks=np.load(out/'segment'/seg[key]['conditions']['pmpose_upper']['mask'],allow_pickle=False)
                    for slot,color in enumerate(((0,186,199),(238,82,142))):
                        use=masks[slot].astype(bool); rgb[use]=(.6*rgb[use]+.4*np.asarray(color)).astype(np.uint8)
                canvas=Image.fromarray(rgb); draw=ImageDraw.Draw(canvas)
                mode='input_rtmw' if col==0 else 'pmpose_upper'
                if col!=1:
                    points=r['methods'][mode]
                    for slot in (0,1):
                        p={x['joint']:x['xy'] for x in points if x['slot']==slot}
                        for a,b in ((13,15),(14,16)):
                            if a in p and b in p: draw.line((*p[a],*p[b]),fill=('#00bac7','#ee528e')[slot],width=2)
                    for p in points:
                        x,y=p['xy']; color=('#00bac7','#ee528e')[p['slot']] if isinstance(p['slot'],int) else '#aaaaaa'
                        draw.ellipse((x-5,y-5,x+5,y+5),fill=color); draw.text((x+5,y),str(p['joint']),fill='white',stroke_width=1,stroke_fill='black')
                elif seg[key]['conditions']:
                    for slot,p in enumerate(seg[key]['conditions']['pmpose_upper']['prompts']):
                        for x,y in p['positive']['xy']:
                            draw.rectangle((x-4,y-4,x+4,y+4),fill=('#00bac7','#ee528e')[slot])
                left=8+644*col; sheet.paste(canvas,(left,top+44))
                caption=('input_rtmw','SAM masks + automatic upper prompts','MaskPose regenerated: pmpose_upper')[col]
                if col==1 and not seg[key]['conditions']: caption='No current pair: no new mask or pose'
                d.text((left,top+24),caption,fill='black')
        path=out/f'preview_{page+1:02d}.png'
        if path.exists(): raise ValueError('Preserve old preview')
        sheet.save(path); files[path.name]=sha(path)
    write(out/'preview_receipt.json',dict(outputs=files,primary_display='pmpose_upper',ground_truth_overlay=False,segmentation_accuracy=None))


def report(out):
    check(out); s=read(out/'summary.json'); pm=read(out/'pmpose_receipt.json'); sam=read(out/'segment_receipt.json'); poses=read(out/'pose_receipt.json')
    lines=['# Pose-guided instance segmentation and lower-candidate regeneration v70','',
        'Same 12 repeatedly used development frames, 26 visible lower points; owner+position on four eligible frames /10 points only. Not an independent benchmark.','',
        '| Method | Position10 /26 | Position20 /26 | Owner+position10 /10 | Owner+position20 /10 | Candidates |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name in METHODS:
        r=s['methods'][name]; lines.append(f"| {name} | {r['position_hits_10px']} | {r['position_hits_20px']} | {r['owner_hits_10px']} | {r['owner_hits_20px']} | {r['candidates']} |")
    lines+=['','## Protocol and limits','',
        'Four mask conditions share the same SAM-pose2seg weights, image encoder, current RGB, boxes and MaskPose model at alpha=0.25. RTMO upper response prompts are not visibility probabilities.',
        'PMPose provides actual presence and visibility fields. Upper-only selection uses COCO indices 0..12; all-body uses merged 23. Select <=3 finite in-image points, with PM probabilities >=0.5. This differs from the paper benchmark and is not a reproduction.',
        'The negative-prompt arm adds <=3 rival upper points separated >=12px from all selected own positives. Negative prompts are a context-dependent ablation, not assumed superior.',
        'SAM receives no box or human prompt. Independent masks may overlap or select the same person. SAM model scores, prompt coverage and pair IoU are not segmentation accuracy.',
        'Missing automatic prompts or masks with <16 pixels abstain for that condition without unmasked fallback. References remain in all denominators. Four no-pair frames keep the old unassigned singleton candidates.',
        'PMPose unmasked lower points are scored separately, to distinguish a pose-model change from a mask effect. Reused RTMW, unmasked MaskPose and DINO-mask baselines are exact unchanged v69 predictions.',
        f"PMPose examples: {pm['original_pose_examples']} + {pm['repeat_pose_examples']} repeats; MaskPose examples: {poses['original_pose_examples']} + {poses['repeat_pose_examples']} repeats; each uses official flip test (2x backbone examples).",
        f"SAM image examples: {sam['original_encoder_examples']} + {sam['repeat_encoder_examples']} repeats; mask decoder queries: {sam['original_decoder_queries']} + {sam['repeat_decoder_queries']} repeats.",
        'Frozen weights, zero training/annotation writes, existing human torso mapping for scoring only, no new DINO inference. No method promotion, no verified persistent IDs, no joint torque/injury/clinical claim.',
        '[SAM-pose2seg](https://arxiv.org/abs/2601.08982), [BMPv2](https://arxiv.org/abs/2601.15200), [official code](https://github.com/MiraPurkrabek/BBoxMaskPose).',
        'Bounded component chaining only: not full iterative BMPv2, not official AP reproduction, no 3D model executed. Old diagnostic data contain mixed scene types and background people; do not generalize to a strictly two-athlete BJJ dataset.','']
    text='\n'.join(lines); path=out/'report.md'
    if path.exists() and path.read_text(encoding='utf-8')!=text: raise ValueError('Frozen report differs')
    if not path.exists(): path.write_text(text,encoding='utf-8')
    write(out/'result_receipt.json',dict(outputs={n:sha(out/n) for n in ('plan.json','pmpose_receipt.json','segment_receipt.json','pose_receipt.json',
        'prediction_receipt.json','predictions.json','summary.json','scored_frames.json','preview_receipt.json','report.md')},model_promoted=False,training_steps=0,annotation_writes=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--action',choices=('prepare','pmpose','segment','pose','predict','score','preview','report'),required=True)
    a=p.parse_args(); globals()[a.action](a.output)
