"""Frozen dense appearance/current-history ownership probe with separate scoring."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_hook_rgb_probe_v1 import save_array
from heel_dense_owner_v68 import SETTINGS,METHODS,prototypes,seeds,infer_owners
from heel_dino_features_v60 import MODEL_SHA,rename_weights,normalize

ROOT=Path('D:/Assign/JIUJITSU'); BASE=ROOT/'data/derived/two_athlete'


def check(out):
    plan=read(out/'plan.json')
    if plan['settings']!=SETTINGS or plan['methods']!=list(METHODS): raise ValueError('Sealed method differs')
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h: raise ValueError('Protected source changed: '+p)
    for n,h in plan['code'].items():
        if sha(Path(__file__).with_name(n))!=h: raise ValueError('Sealed code changed')
    return plan


def prepare(out):
    old=BASE/'lower_owner_partial_v17'; prior=read(old/'plan.json'); source=BASE/'heel_event_fallback_v12/inference/cache'
    protected=dict(read(BASE/'heel_interaction_v67/plan.json')['protected'])
    latest=BASE/'heel_interaction_v67/deployment_receipt.json'
    for n,h in read(latest)['copied'].items(): protected[str(ROOT/n)]=h
    protected[str(latest)]=sha(latest); protected.update(prior['protected'])
    for folder in (old,BASE/'lower_owner_compare_v16',BASE/'lower_owner_temporal_v19'):
        for p in folder.rglob('*'):
            if p.is_file(): protected[str(p)]=sha(p)
    temporal={t['frame']['key']:t for t in read(BASE/'lower_owner_temporal_v19/plan.json')['tasks']}
    auto={r['frame']['key']:r for r in read(old/'analysis/frames.json')}
    frames={}; tasks=[]
    def add(pair):
        t=pair['task']; f=dict(image=t['image'],image_sha256=t['image_sha256'])
        if sha(Path(f['image']))!=f['image_sha256']: raise ValueError('Current/past RGB changed')
        frames.setdefault(f['image_sha256'],f); protected[f['image']]=f['image_sha256']; return f['image_sha256']
    for t in prior['tasks']:
        key=t['frame']['key']; pair=read(Path(t['pair_path'])); points=auto[key]['methods']['partial_rtmw']['predictions']
        current=None; past=[]
        if pair['selected_people']:
            current=add(pair)
            if pair['task']['image_sha256']!=t['frame']['image_sha256']: raise ValueError('Reference frame RGB differs')
            for name in temporal[key]['past_pair_keys']:
                path=source/(name+'.json'); r=read(path); protected[str(path)]=sha(path)
                dt=pair['task']['source_time_s']-r['task']['source_time_s']
                if r['task']['case']!=pair['task']['case'] or not 0<dt<=1.+1e-8 or len(r['selected_people'])!=2: raise ValueError('Past-only same-case pair required')
                past.append(dict(feature_key=add(r),people=r['selected_people'],time_s=r['task']['source_time_s'],key=name))
            if len(past)>3: raise ValueError('Fixed history budget exceeded')
        tasks.append(dict(frame=t['frame'],image=t['image'],people=pair['selected_people'],points=points,
            current_feature_key=current,past=past,predictions_use_human_points=False))
    model=BASE/'heel_dino_v60/features/model'; runtime_plan=read(BASE/'heel_dino_v60/features/method_plan.json')
    if sha(model/'model.safetensors')!=MODEL_SHA: raise ValueError('Pinned DINOv2 model differs')
    for n,h in read(model/'receipt.json')['file_sha256'].items():
        if sha(model/n)!=h: raise ValueError('Frozen model file changed')
        protected[str(model/n)]=h
    for p in (model/'receipt.json',BASE/'heel_dino_v60/features/method_plan.json'): protected[str(p)]=sha(p)
    runtime=Path(runtime_plan['runtime'])
    for n,h in (('models/dinov2/modeling_dinov2.py',runtime_plan['runtime_code_sha256']),('conversion_mapping.py',runtime_plan['conversion_registry_sha256'])):
        protected[str(runtime/'transformers'/n)]=h
    out.mkdir(parents=True,exist_ok=True)
    write(out/'plan.json',dict(settings=SETTINGS,methods=list(METHODS),tasks=tasks,frames=list(frames.values()),model=str(model),runtime=str(runtime),
        protected=protected,code={n:sha(Path(__file__).with_name(n)) for n in
            ('heel_dense_owner_v68.py','heel_dense_owner_probe_v68.py','test_heel_dense_owner_v68.py','heel_dino_features_v60.py','lower_owner_temporal_v19.py')},
        model_sha256=MODEL_SHA,reference_revision=read(old/'analysis/summary.json')['source_review_revision'],
        human_reference_in_prediction_inputs=False,independent_test=False,training_steps=0,
        references=['https://arxiv.org/abs/2304.07193','https://arxiv.org/abs/2305.15347',
            'https://ora.ox.ac.uk/objects/uuid%3Af2502eef-812d-42e5-be27-21c8e05bc8d7']))
    check(out); print(dict(prepared=True,frames=len(frames),current_pairs=sum(bool(t['people']) for t in tasks),history_inputs=sum(len(t['past']) for t in tasks),human_points_used=False),flush=True)


def infer(out):
    import os
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8'); os.environ.setdefault('HF_HUB_OFFLINE','1'); os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    plan=check(out); cache=out/'features'; cache.mkdir(exist_ok=True)
    model=None; new=0
    for ordinal,f in enumerate(plan['frames']):
        folder=cache/f['image_sha256']; folder.mkdir(exist_ok=True); receipt=folder/'receipt.json'
        if not receipt.exists():
            import torch,torchvision
            from PIL import Image
            from torchvision.transforms import functional as F,InterpolationMode
            if model is None:
                sys.path.insert(0,plan['runtime'])
                import transformers
                from transformers import Dinov2Config,Dinov2Model
                from safetensors.torch import load_file
                if not torch.cuda.is_available(): raise ValueError('Configured GPU required')
                torch.set_num_threads(4); torch.manual_seed(2700); torch.use_deterministic_algorithms(True)
                torch.backends.cudnn.benchmark=False; torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
                config=Dinov2Config.from_json_file(Path(plan['model'])/'config.json'); config._attn_implementation='sdpa'
                if (config.hidden_size,config.num_hidden_layers,config.patch_size)!=(768,12,14): raise ValueError('Pinned architecture differs')
                model=Dinov2Model(config); state,mapping=rename_weights(load_file(str(Path(plan['model'])/'model.safetensors'),device='cpu'))
                model.load_state_dict(state,strict=True); model.eval().requires_grad_(False).cuda()
                processor=read(Path(plan['model'])/'preprocessor_config.json'); mean,std=processor['image_mean'],processor['image_std']
                write(out/'runtime.json',dict(torch=torch.__version__,torchvision=torchvision.__version__,transformers=transformers.__version__,numpy=np.__version__,
                    device=torch.cuda.get_device_name(),fp32=True,tf32=False,batch=1,strict_load=True,projection_renames=mapping,
                    mean=mean,std=std,position_interpolation='installed native bicubic',encoder_updates=0))
            with Image.open(f['image']) as im:
                if im.size!=(640,360): raise ValueError('Native shape differs')
                rgb=np.asarray(im.convert('RGB')).copy()
            x=F.resize(torch.from_numpy(rgb).permute(2,0,1),[504,896],interpolation=InterpolationMode.BILINEAR,antialias=True)
            x=F.normalize(F.convert_image_dtype(x,torch.float32),mean,std)
            batch=F.pad(x,[0,196,0,196],fill=0)[None].cuda()
            def encode():
                with torch.inference_mode(): hidden=model(pixel_values=batch).last_hidden_state
                if hidden.shape!=(1,4097,768): raise ValueError('Actual 64x64 token grid differs')
                dense=hidden[0,1:].reshape(64,64,768)[14:50].cpu().numpy()
                return normalize(dense)
            torch.cuda.synchronize(); start=time.perf_counter(); dense=encode(); torch.cuda.synchronize(); elapsed=time.perf_counter()-start; new+=1
            error=None
            if ordinal==0:
                repeated=encode(); new+=1; error=float(np.abs(dense-repeated).max())
                if error>1e-5: raise ValueError('Repeated dense inference differs')
            save_array(folder/'dense.npy',dense)
            write(receipt,dict(frame=f,plan_sha256=sha(out/'plan.json'),array_sha256=sha(folder/'dense.npy'),forward_s=elapsed,
                repeat_max_abs_error=error,verification_examples=int(ordinal==0)))
        r=read(receipt)
        if r['frame']!=f or r['plan_sha256']!=sha(out/'plan.json') or r['array_sha256']!=sha(folder/'dense.npy'): raise ValueError('Dense cache identity differs')
        print(dict(frame=ordinal+1,total=len(plan['frames']),new_encoder_examples_this_run=new),flush=True)
    write(out/'feature_receipt.json',dict(plan_sha256=sha(out/'plan.json'),frames=len(plan['frames']),verification_examples=1,
        cache={f['image_sha256']:sha(cache/f['image_sha256']/'receipt.json') for f in plan['frames']},encoder_updates=0,training_steps=0))
    print(dict(complete=True,new_encoder_examples_this_run=new,encoder_updates=0),flush=True)


def predict(out):
    plan=check(out); receipt=read(out/'feature_receipt.json'); features={}
    if receipt['plan_sha256']!=sha(out/'plan.json') or len(receipt['cache'])!=len(plan['frames']): raise ValueError('Incomplete dense features')
    for f in plan['frames']:
        key=f['image_sha256']; folder=out/'features'/key; r=read(folder/'receipt.json')
        if sha(folder/'receipt.json')!=receipt['cache'][key] or sha(folder/'dense.npy')!=r['array_sha256']: raise ValueError('Feature cache changed')
        a=np.load(folder/'dense.npy',allow_pickle=False)
        if a.shape!=(36,64,768) or not np.isfinite(a).all(): raise ValueError('Dense grid contract')
        features[key]=a
    rows=[]; maps=out/'maps'; maps.mkdir(exist_ok=True)
    for t in plan['tasks']:
        key=t['frame']['key']; costs={}
        if t['people']:
            past=[prototypes(features[p['feature_key']],seeds(p['people'])) for p in t['past']]
            result,costs=infer_owners(t['people'],t['points'],features[t['current_feature_key']],past)
        else:
            result=dict(methods={m:[dict(p) for p in t['points']] for m in METHODS},decisions={},seeds=None,history_bridges=[])
        for pred in result['methods'].values():
            if [(p['joint'],p['kind'],p['xy'],p['raw_response']) for p in pred]!=[(p['joint'],p['kind'],p['xy'],p['raw_response']) for p in t['points']]: raise ValueError('Current coordinates/types/order changed')
        arrays={}
        for name,values in costs.items():
            p=maps/(key+'_'+name+'.npy'); save_array(p,values); arrays[p.name]=sha(p)
        rows.append(dict(frame=t['frame'],image=t['image'],**result,map_sha256=arrays))
        print(dict(predicted=key,seed_cells=None if result['seeds'] is None else [len(s) for s in result['seeds']],
            history_bridges=sum(b['mapping'] is not None for b in result['history_bridges'])),flush=True)
    write(out/'predictions.json',rows)
    write(out/'prediction_receipt.json',dict(plan_sha256=sha(out/'plan.json'),feature_receipt_sha256=sha(out/'feature_receipt.json'),
        predictions_sha256=sha(out/'predictions.json'),ground_truth_inputs=False,training_steps=0,coordinate_changes=0))


def score(out):
    from lower_owner_evaluate_v16 import evaluate
    plan=check(out); r=read(out/'prediction_receipt.json')
    if r['plan_sha256']!=sha(out/'plan.json') or r['predictions_sha256']!=sha(out/'predictions.json'): raise ValueError('Frozen predictions changed')
    original={r['frame']['key']:r for r in read(BASE/'lower_owner_partial_v17/analysis/frames.json')}
    refs={r['frame']['key']:r for r in read(BASE/'lower_owner_compare_v16/analysis/frames.json')}
    stats={m:Counter() for m in METHODS}; rows=[]; changes={m:[] for m in METHODS}
    for row in read(out/'predictions.json'):
        key=row['frame']['key']; ref=refs[key]['reference']; mapping=refs[key]['owner_association']['60.0']['mapping']
        mapping={int(k):v for k,v in mapping.items()} if mapping is not None else None
        results={}
        for m,pred in row['methods'].items():
            geom=evaluate(ref['points'],pred,None,10.,False); geom20=evaluate(ref['points'],pred,None,20.,False)
            owner=evaluate(ref['points'],pred,mapping,10.,True) if ref['owner_reference_eligible'] else None
            owner20=evaluate(ref['points'],pred,mapping,20.,True) if ref['owner_reference_eligible'] else None
            stats[m].update(dict(reference_points=len(ref['points']),geometry_hits_10px=geom['hits'],geometry_hits_20px=geom20['hits'],
                owner_reference_points=len(ref['points']) if owner is not None else 0,owner_hits_10px=owner['hits'] if owner else 0,
                owner_hits_20px=owner20['hits'] if owner20 else 0,lower_candidates=len(pred),
                reassigned_candidates=sum(isinstance(p['slot'],int) and p['slot']!=p.get('input_slot',p['slot']) for p in pred),
                withheld_candidates=sum(p['slot'] is None for p in pred)))
            results[m]=dict(predictions=pred,geometry=geom,geometry20=geom20,owner=owner,owner20=owner20)
            if geom!=original[key]['methods']['partial_rtmw']['geometry']: raise ValueError('Fixed position baseline differs')
            if m=='input_slot' and owner!=original[key]['methods']['partial_rtmw']['owner']: raise ValueError('Owner baseline differs')
        if ref['owner_reference_eligible']:
            base={x['reference'] for x in results['input_slot']['owner']['matches']}
            for m in METHODS:
                current={x['reference'] for x in results[m]['owner']['matches']}
                changes[m].append(dict(frame=key,gained=sorted(current-base),lost=sorted(base-current)))
        rows.append(dict(**{k:v for k,v in row.items() if k!='methods'},reference=ref,fixed_input_mapping=mapping,methods=results))
    summary=dict(methods={m:dict(v) for m,v in stats.items()},changes=changes,review_revision=plan['reference_revision'],
        human_points_in_predictions=False,human_torso_mapping_for_evaluation_only=True,training_steps=0,
        coordinates_changed=0,independent_test=False,precision=None,model_promoted=False,persistent_ids_validated=False)
    write(out/'scored_frames.json',rows); write(out/'summary.json',summary)
    print(dict(methods=summary['methods'],independent_test=False),flush=True)


def preview(out):
    from PIL import Image,ImageDraw
    plan=check(out); rows=read(out/'predictions.json'); outputs={}
    for page in range(6):
        sheet=Image.new('RGB',(1296,860),'white'); d=ImageDraw.Draw(sheet)
        d.text((8,8),'Input slots vs DINO appearance paths + past upper features | colors NOT verified athlete IDs',fill='black')
        for ordinal,row in enumerate(rows[page*2:page*2+2]):
            top=32+412*ordinal; t=plan['tasks'][page*2+ordinal]
            d.text((8,top),row['frame']['key']+' | current automatic candidates preserved | no hidden joints filled',fill='black')
            for panel,mode in enumerate(('input_slot','graph_history')):
                with Image.open(row['image']) as im: im=im.convert('RGB')
                overlay=ImageDraw.Draw(im)
                seed=row['seeds']
                if seed is not None:
                    for slot,cells in enumerate(seed):
                        for index in cells:
                            x=(index%64+.5)*10; y=(index//64+.5)*10
                            overlay.rectangle((x-3,y-3,x+3,y+3),fill=('#00bac7','#ee528e')[slot])
                for p in row['methods'][mode]:
                    color=('#00bac7','#ee528e')[p['slot']] if isinstance(p['slot'],int) else '#aaaaaa'
                    x,y=p['xy']; overlay.ellipse((x-5,y-5,x+5,y+5),fill=color)
                    overlay.text((x+5,y),str(p['joint']),fill='white',stroke_width=1,stroke_fill='black')
                sheet.paste(im,(8+640*panel,top+42))
                d.text((8+640*panel,top+22),mode+' | squares=automatic upper seeds; dots=fixed knee/ankle candidates',fill='black')
        p=out/f'preview_{page+1:02d}.png'
        if p.exists(): raise ValueError('Preserve prior preview')
        sheet.save(p); outputs[p.name]=sha(p)
    write(out/'preview_receipt.json',dict(outputs=outputs,frames=12,ground_truth_overlay=False,visual_accuracy=None))


def report(out):
    result=read(out/'summary.json'); lines=['# DINO dense appearance paths and past-upper ownership v68','',
        'Same 12 development frames / 26 visible lower points / four torso-eligible frames with 10 owner-reference points. Not independent accuracy.','',
        '| Method | Position 10px /26 | Owner+position 10px /10 | Owner+position 20px /10 | Reassigned | Withheld |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for m in METHODS:
        s=result['methods'][m]; lines.append(f"| {m} | {s['geometry_hits_10px']} | {s['owner_hits_10px']} | {s['owner_hits_20px']} | {s['reassigned_candidates']} | {s['withheld_candidates']} |")
    lines+=['','## Interpretation','',
        'Frozen DINOv2 base at 896px gives contextual 36x64 scene patch descriptors, nominally 10 native pixels per patch. Upscaling does not create new native detail.',
        'Automatic torso-interior seeds are hypotheses. They can include the other athlete, skin, mat or incorrect body parts. Appearance similarity is not identity.',
        'Past prototypes are from <=1s and up to three earlier same-case observed pairs; one-to-one cosine matching abstains on ambiguity. This is not validated persistent athlete tracking.',
        'Dijkstra path costs include local cosine discontinuity and an upper-prototype term. Rival seed barriers and detector-box union constrain paths, not true foreground.',
        'Pure geometric step cost uses identical nodes and seeds as a spatial control. Whole-body visibility and anatomical/left-right correctness are unvalidated.',
        'Coordinates, joint types and current candidate order are fixed. Only owner-slot proposals change. Unsupported proposals retain input slots, except the separately scored selective arm.',
        'Human lower points and torso anchors are used ONLY for scoring after prediction receipt sealing. The existing evaluation slot-to-human mapping and denominators are unchanged.',
        'Unknown reference points are not negative labels. There is no whole-output precision or real-world false-positive estimate, injury probability, joint angle/torque or safety claim.',
        '[DINOv2](https://arxiv.org/abs/2304.07193), [dense correspondence](https://arxiv.org/abs/2305.15347), [geodesic segmentation reference](https://ora.ox.ac.uk/objects/uuid%3Af2502eef-812d-42e5-be27-21c8e05bc8d7).',
        'No Stable Diffusion model, star-convex graph cut, or official benchmark reproduction is performed. SciPy Dijkstra is used for an explicit exploratory appearance-path probe.','']
    text='\n'.join(lines); p=out/'report.md'
    if p.exists() and p.read_text(encoding='utf-8')!=text: raise ValueError('Frozen report differs')
    if not p.exists(): p.write_text(text,encoding='utf-8')
    write(out/'result_receipt.json',dict(outputs={n:sha(out/n) for n in ('plan.json','feature_receipt.json','prediction_receipt.json','predictions.json','scored_frames.json','summary.json','report.md')},training_steps=0,model_promoted=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); p.add_argument('--action',choices=('prepare','infer','predict','score','preview','report'),required=True)
    a=p.parse_args(); {'prepare':prepare,'infer':infer,'predict':predict,'score':score,'preview':preview,'report':report}[a.action](a.output)
