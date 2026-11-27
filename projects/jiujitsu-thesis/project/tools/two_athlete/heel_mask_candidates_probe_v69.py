"""Fixed-input MaskPose regeneration with prediction sealing before scoring."""
import argparse
import copy
from collections import Counter
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_hook_rgb_probe_v1 import save_array
from heel_mask_candidates_v69 import SETTINGS,CONDITIONS,METHODS,rival_suppression,boxes,predictions
from maskpose_probe import MODEL_HASH,COMMIT

ROOT=Path('D:/Assign/JIUJITSU'); BASE=ROOT/'data/derived/two_athlete'
CODE=('heel_mask_candidates_v69.py','heel_mask_candidates_probe_v69.py',
      'test_heel_mask_candidates_v69.py','maskpose_probe.py','lower_owner_evaluate_v16.py',
      'heel_setup_geometry_probe_v1.py','heel_hook_rgb_probe_v1.py')


def check(out):
    p=read(out/'plan.json')
    if p['settings']!=SETTINGS or p['methods']!=list(METHODS): raise ValueError('Sealed method differs')
    for name,h in p['protected'].items():
        if sha(Path(name))!=h: raise ValueError('Protected source changed: '+name)
    for name,h in p['code'].items():
        if sha(Path(__file__).with_name(name))!=h: raise ValueError('Sealed code changed')
    return p


def prepare(out):
    prior=BASE/'heel_dense_owner_v68'; old=read(prior/'plan.json')
    protected=dict(old['protected']); receipt=prior/'deployment_receipt.json'
    for n,h in read(receipt)['copied'].items(): protected[str(ROOT/n)]=h
    protected[str(receipt)]=sha(receipt)
    vendor=BASE/'vendor/bboxmaskpose'
    git=lambda *args:subprocess.check_output(['git','-C',str(vendor),*args],text=True).strip()
    if git('rev-parse','HEAD')!=COMMIT or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Pinned vendor differs')
    for path in vendor.rglob('*'):
        if path.is_file() and path.suffix in ('.py','.yaml','.yml','.json') and '.git' not in path.parts:
            protected[str(path)]=sha(path)
    model=BASE/'models/MaskPose-s-1.1.0.pth'
    if sha(model)!=MODEL_HASH: raise ValueError('Pinned MaskPose weights differ')
    protected[str(model)]=MODEL_HASH
    tasks=[]
    for t in old['tasks']:
        maps={}
        if t['people']:
            boxes(t['people'])
            for name in ('geometry_current','graph_current','graph_history'):
                path=prior/'maps'/(t['frame']['key']+'_'+name+'.npy')
                protected[str(path)]=sha(path); maps[name]=str(path)
        tasks.append(dict(frame=t['frame'],image=t['image'],people=t['people'],
            boxes=boxes(t['people']) if t['people'] else [],original_points=t['points'],maps=maps))
    out.mkdir(parents=True,exist_ok=True)
    write(out/'plan.json',dict(settings=SETTINGS,methods=list(METHODS),tasks=tasks,protected=protected,
        code={n:sha(Path(__file__).with_name(n)) for n in CODE},model=str(model),vendor=str(vendor),
        model_sha256=MODEL_HASH,vendor_commit=COMMIT,reference_revision=old['reference_revision'],
        predictions_use_human_points=False,labels_seen_in_prior_phases=True,independent_test=False,
        sources=['https://openaccess.thecvf.com/content/ICCV2025/html/Purkrabek_Detection_Pose_Estimation_and_Segmentation_for_Multiple_Bodies_Closing_the_ICCV_2025_paper.html',
                 'https://github.com/MiraPurkrabek/BBoxMaskPose','https://arxiv.org/abs/2304.07193'],
        full_bboxmaskpose_reproduction=False,segmentation_ground_truth=False,training_steps=0))
    check(out); print(dict(prepared=True,frames=len(tasks),pair_frames=sum(bool(t['people']) for t in tasks),conditions=len(CONDITIONS)),flush=True)


def infer(out):
    plan=check(out); cache=out/'cache'; cache.mkdir(exist_ok=True)
    model=None; new=0; masks_dir=out/'masks'; masks_dir.mkdir(exist_ok=True)
    for t in plan['tasks']:
        key=t['frame']['key']; path=cache/(key+'.json')
        if not path.exists():
            variants={}; elapsed={}; input_arrays={}; mask_arrays={}; repeat=None
            if t['people']:
                import cv2
                import torch
                if model is None:
                    np.random.seed(0); torch.manual_seed(0); torch.set_num_threads(4)
                    torch.use_deterministic_algorithms(True)
                    sys.path.insert(0,plan['vendor'])
                    import mmpose
                    from mmpose.apis import inference_topdown
                    from maskpose_probe import load_model
                    if not Path(mmpose.__file__).resolve().is_relative_to(Path(plan['vendor']).resolve()):
                        raise ValueError('Non-vendor mmpose imported')
                    model=load_model(Path(plan['vendor']),Path(plan['model']))
                    pipeline=copy.deepcopy(model.cfg.test_dataloader.dataset.pipeline)
                    if not model.cfg.model.test_cfg.flip_test: raise ValueError('Official flip test required')
                    write(out/'runtime.json',dict(torch=torch.__version__,numpy=np.__version__,
                        mmpose_module=mmpose.__file__,device='cpu',threads=4,strict_weights=True,
                        flip_test=True,encoder_updates=0,training_steps=0,input_shape=[2,3,256,192]))
                captured=[]
                hook=model.data_preprocessor.register_forward_hook(lambda module,args,result:captured.append(result['inputs'].detach().cpu().numpy().copy()))
                try:
                    bgr=cv2.imdecode(np.fromfile(t['image'],np.uint8),cv2.IMREAD_COLOR)
                    if bgr is None or bgr.shape!=(360,640,3): raise ValueError('Native shape differs')
                    maps={n:rival_suppression(np.load(p,allow_pickle=False)) for n,p in t['maps'].items()}
                    for condition,(name,alpha) in CONDITIONS.items():
                        pipeline_now=copy.deepcopy(pipeline)
                        if name is None:
                            pipeline_now=[p for p in pipeline_now if p['type']!='MaskBackground']
                            mask=None
                        else:
                            mask=maps[name]
                            stages=[p for p in pipeline_now if p['type']=='MaskBackground']
                            if len(stages)!=1: raise ValueError('One actual masking stage required')
                            stages[0].update(alpha=alpha,prob=1.,erode_prob=0.,dilate_prob=0.,continue_on_failure=False)
                            mp=masks_dir/(key+'_'+condition+'.npy'); save_array(mp,mask); mask_arrays[mp.name]=sha(mp)
                        model.cfg.test_dataloader.dataset.pipeline=pipeline_now
                        captured.clear(); start=time.perf_counter()
                        with torch.inference_mode():
                            result=inference_topdown(model,bgr,bboxes=np.asarray(t['boxes'],np.float32),masks=mask)
                        elapsed[condition]=time.perf_counter()-start; new+=2
                        xy=np.stack([p.pred_instances.keypoints[0] for p in result])
                        scores=np.stack([p.pred_instances.keypoint_scores[0] for p in result])
                        if xy.shape!=(2,23,2) or scores.shape!=(2,23) or not np.isfinite(xy).all() or not np.isfinite(scores).all():
                            raise ValueError('Actual pose output differs')
                        if len(captured)!=1 or captured[0].shape!=(2,3,256,192) or not np.isfinite(captured[0]).all():
                            raise ValueError('Actual network input capture failed')
                        actual=captured[0].copy(); ip=cache/(key+'_'+condition+'_inputs.npy')
                        save_array(ip,actual); input_arrays[ip.name]=sha(ip)
                        variants[condition]=[dict(xy=x.tolist(),scores=s.tolist()) for x,s in zip(xy,scores)]
                        if key==plan['tasks'][0]['frame']['key'] and condition=='no_mask':
                            captured.clear()
                            with torch.inference_mode(): repeated=inference_topdown(model,bgr,bboxes=np.asarray(t['boxes'],np.float32),masks=None)
                            rxy=np.stack([p.pred_instances.keypoints[0] for p in repeated])
                            rs=np.stack([p.pred_instances.keypoint_scores[0] for p in repeated]); new+=2
                            if not np.array_equal(xy,rxy) or not np.array_equal(scores,rs) or len(captured)!=1 or not np.array_equal(actual,captured[0]):
                                raise ValueError('Exact repeated MaskPose inference differs')
                            repeat=dict(exact_xy=True,exact_scores=True,exact_inputs=True,repeated_pose_examples=2)
                    # Verify that every nonempty mask actually changes the model input.
                    unmasked=np.load(cache/(key+'_no_mask_inputs.npy'),allow_pickle=False)
                    for condition in list(CONDITIONS)[1:]:
                        actual=np.load(cache/(key+'_'+condition+'_inputs.npy'),allow_pickle=False)
                        if not np.array_equal(maps[CONDITIONS[condition][0]],np.ones((2,360,640),np.uint8)) and np.array_equal(actual,unmasked):
                            raise ValueError('Mask was silently ignored by pipeline')
                finally: hook.remove()
            write(path,dict(task=t,variants=variants,elapsed_s=elapsed,input_arrays=input_arrays,
                mask_arrays=mask_arrays,repeat_verification=repeat,plan_sha256=sha(out/'plan.json'),
                model_sha256=MODEL_HASH,training_steps=0))
        row=read(path)
        if row['task']!=t or row['plan_sha256']!=sha(out/'plan.json') or row['model_sha256']!=MODEL_HASH: raise ValueError('Cached task differs')
        if bool(row['variants'])!=bool(t['people']) or (t['people'] and set(row['variants'])!=set(CONDITIONS)): raise ValueError('Incomplete conditions')
        for name,h in row['input_arrays'].items():
            if sha(cache/name)!=h: raise ValueError('Actual network input changed')
        for name,h in row['mask_arrays'].items():
            if sha(masks_dir/name)!=h: raise ValueError('Mask changed')
        print(dict(frame=key,new_pose_examples_this_run=new,pair=bool(t['people'])),flush=True)
    write(out/'inference_receipt.json',dict(plan_sha256=sha(out/'plan.json'),
        cache={t['frame']['key']+'.json':sha(cache/(t['frame']['key']+'.json')) for t in plan['tasks']},
        original_pose_examples=2*len(CONDITIONS)*sum(bool(t['people']) for t in plan['tasks']),
        repeat_pose_examples=2,flip_test_backbone_multiplier=2,training_steps=0,annotation_writes=0))
    print(dict(complete=True,new_pose_examples_this_run=new,training_steps=0),flush=True)


def predict(out):
    plan=check(out); receipt=read(out/'inference_receipt.json'); rows=[]
    if receipt['plan_sha256']!=sha(out/'plan.json'): raise ValueError('Inference plan differs')
    for t in plan['tasks']:
        name=t['frame']['key']+'.json'; path=out/'cache'/name
        if sha(path)!=receipt['cache'][name]: raise ValueError('Inference record changed')
        r=read(path); methods,gate=predictions(t['original_points'],t['people'],r['variants'])
        rows.append(dict(frame=t['frame'],image=t['image'],methods=methods,torso_gate=gate))
    write(out/'predictions.json',rows)
    write(out/'prediction_receipt.json',dict(plan_sha256=sha(out/'plan.json'),
        predictions_sha256=sha(out/'predictions.json'),human_points_in_inputs=False,training_steps=0))


def score(out):
    from lower_owner_evaluate_v16 import evaluate
    plan=check(out); receipt=read(out/'prediction_receipt.json')
    if receipt['plan_sha256']!=sha(out/'plan.json') or receipt['predictions_sha256']!=sha(out/'predictions.json'): raise ValueError('Frozen prediction differs')
    original={r['frame']['key']:r for r in read(BASE/'heel_dense_owner_v68/scored_frames.json')}
    stats={n:Counter() for n in METHODS}; rows=[]; changes={n:[] for n in METHODS}
    for r in read(out/'predictions.json'):
        old=original[r['frame']['key']]; ref=old['reference']; eligible=ref['owner_reference_eligible']; mapping=old['fixed_input_mapping']
        mapping={int(k):v for k,v in mapping.items()} if mapping is not None else None
        results={}
        for n,pred in r['methods'].items():
            geometry=evaluate(ref['points'],pred,None,10.,False); geometry20=evaluate(ref['points'],pred,None,20.,False)
            owner=evaluate(ref['points'],pred,mapping,10.,True) if eligible else None
            owner20=evaluate(ref['points'],pred,mapping,20.,True) if eligible else None
            stats[n].update(dict(reference_points=len(ref['points']),position_hits_10px=geometry['hits'],position_hits_20px=geometry20['hits'],
                owner_reference_points=len(ref['points']) if eligible else 0,owner_hits_10px=owner['hits'] if eligible else 0,
                owner_hits_20px=owner20['hits'] if eligible else 0,candidates=len(pred),eligible_position_hits_10px=geometry['hits'] if eligible else 0))
            results[n]=dict(predictions=pred,geometry=geometry,geometry20=geometry20,owner=owner,owner20=owner20)
            if n=='input_rtmw' and (geometry!=old['methods']['input_slot']['geometry'] or owner!=old['methods']['input_slot']['owner']):
                raise ValueError('Old baseline changed')
        if eligible:
            base={m['reference'] for m in results['input_rtmw']['owner']['matches']}
            for n in METHODS:
                cur={m['reference'] for m in results[n]['owner']['matches']}
                changes[n].append(dict(frame=r['frame']['key'],gained=sorted(cur-base),lost=sorted(base-cur)))
        rows.append(dict(**{k:v for k,v in r.items() if k!='methods'},reference=ref,fixed_mapping=mapping,methods=results))
    write(out/'scored_frames.json',rows)
    summary=dict(methods={n:dict(v) for n,v in stats.items()},changes=changes,review_revision=plan['reference_revision'],
        fixed_mapping_for_all_methods=True,human_points_in_predictions=False,training_steps=0,annotation_writes=0,
        independent_test=False,whole_output_precision=None,model_promoted=False,clinical_results=None)
    write(out/'summary.json',summary); print(summary['methods'],flush=True)


def preview(out):
    from PIL import Image,ImageDraw
    rows=read(out/'predictions.json'); outputs={}
    modes=('input_rtmw','no_mask','appearance_history_025')
    for page in range(6):
        sheet=Image.new('RGB',(1944,864),'white'); d=ImageDraw.Draw(sheet)
        d.text((8,8),'Current input vs regenerated MaskPose | colors = unverified box slots, NOT athlete IDs',fill='black')
        for i,r in enumerate(rows[page*2:page*2+2]):
            top=32+i*416; d.text((8,top),r['frame']['key']+' | all points automatic; no ground truth overlay',fill='black')
            for column,n in enumerate(modes):
                with Image.open(r['image']) as image: im=image.convert('RGB')
                draw=ImageDraw.Draw(im); pred=r['methods'][n]
                for slot in (0,1):
                    p={x['joint']:x['xy'] for x in pred if x['slot']==slot}
                    for a,b in ((13,15),(14,16)):
                        if a in p and b in p: draw.line((*p[a],*p[b]),fill=('#00bac7','#ee528e')[slot],width=2)
                for p in pred:
                    x,y=p['xy']; color=('#00bac7','#ee528e')[p['slot']] if isinstance(p['slot'],int) else '#aaaaaa'
                    draw.ellipse((x-5,y-5,x+5,y+5),fill=color)
                    draw.text((x+5,y),str(p['joint']),fill='white',stroke_width=1,stroke_fill='black')
                left=8+column*644; sheet.paste(im,(left,top+44))
                d.text((left,top+24),n+' | projected knee-ankle only; side/visibility unverified',fill='black')
        path=out/f'preview_{page+1:02d}.png'
        if path.exists(): raise ValueError('Preserve old preview')
        sheet.save(path); outputs[path.name]=sha(path)
    # Show captured network inputs, not an assumed synthetic masking effect.
    key=rows[0]['frame']['key']; audit=Image.new('RGB',(1224,320),'white'); d=ImageDraw.Draw(audit)
    for col,n in enumerate(('no_mask','geometry_025','appearance_history_025')):
        a=np.load(out/'cache'/(key+'_'+n+'_inputs.npy'),allow_pickle=False)
        d.text((col*408+4,4),key+' / '+n+' / actual network RGB',fill='black')
        for slot in (0,1):
            pixels=np.clip(a[slot].transpose(1,2,0)*[58.395,57.12,57.375]+[123.675,116.28,103.53],0,255).round().astype(np.uint8)
            audit.paste(Image.fromarray(pixels),(col*408+slot*200+4,40))
    path=out/'actual_inputs.png'
    if path.exists(): raise ValueError('Preserve input audit')
    audit.save(path); outputs[path.name]=sha(path)
    write(out/'preview_receipt.json',dict(outputs=outputs,ground_truth_overlay=False,verified_ids=False))


def report(out):
    plan=check(out); s=read(out/'summary.json'); receipt=read(out/'inference_receipt.json')
    lines=['# Automatic-mask-conditioned candidate regeneration v69','',
        'Same 12 development frames /26 visible reference points; owner+position only on four frames /10 points. Single reviewer, repeatedly used reference, not independent accuracy.','',
        '| Method | Position 10px /26 | Position 20px /26 | Owner+position 10px /10 | Owner+position 20px /10 | Candidates |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for n in METHODS:
        x=s['methods'][n]; lines.append(f"| {n} | {x['position_hits_10px']} | {x['position_hits_20px']} | {x['owner_hits_10px']} | {x['owner_hits_20px']} | {x['candidates']} |")
    lines+=['','## Controls and limits','',
        'Six new conditions use the same frozen MaskPose, unchanged current detector boxes, RGB, native frame, input resolution and official horizontal flip test.',
        'input_rtmw is the preserved historical baseline, not a same-architecture control. Mask effect must be compared against no_mask and the geometric cost control at the same alpha.',
        'Automatic DINO/geometry costs suppress only rival-preferred cells by relative margin >=0.10. Unreachable and ambiguous cells are unchanged. No ground-truth masks or coordinates enter predictions.',
        'This mask is NOT foreground segmentation. It can suppress the wrong athlete/body part, including mat or clothing. Stronger alpha 0.50 is an explicit exploratory override; official MaskPose config uses 0.25.',
        'New poses change coordinates. They still use input box slots, not a verified tracker. Torso gating checks agreement with automatic anchors, not physical identity.',
        'Four no-pair frames retain the old unassigned singleton candidates exactly. A second athlete is not invented.',
        'All denominators and the old evaluation-only human torso mapping are fixed. No model-dependent reference exclusions or new labels.',
        f"Original pose examples: {receipt['original_pose_examples']}; repeat verification: {receipt['repeat_pose_examples']}; each uses two backbone evaluations due to flip test.",
        'Frozen weights, zero training steps, no whole-output precision or injury/torque/clinical prevention estimate. No method is promoted by this exploratory comparison.',
        '[MaskPose/BMP paper](https://openaccess.thecvf.com/content/ICCV2025/html/Purkrabek_Detection_Pose_Estimation_and_Segmentation_for_Multiple_Bodies_Closing_the_ICCV_2025_paper.html), [official code](https://github.com/MiraPurkrabek/BBoxMaskPose), [DINOv2](https://arxiv.org/abs/2304.07193).',
        'The full iterative BMP/BMPv2 or SAM-pose2seg system is not executed. This is a bounded DINO-cost-mask -> MaskPose component experiment.','']
    text='\n'.join(lines); p=out/'report.md'
    if p.exists() and p.read_text(encoding='utf-8')!=text: raise ValueError('Frozen report differs')
    if not p.exists(): p.write_text(text,encoding='utf-8')
    write(out/'result_receipt.json',dict(outputs={n:sha(out/n) for n in ('plan.json','inference_receipt.json',
        'prediction_receipt.json','predictions.json','scored_frames.json','summary.json','preview_receipt.json','report.md')},
        training_steps=0,model_promoted=False,annotation_writes=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--action',choices=('prepare','infer','predict','score','preview','report'),required=True)
    a=p.parse_args(); globals()[a.action](a.output)
