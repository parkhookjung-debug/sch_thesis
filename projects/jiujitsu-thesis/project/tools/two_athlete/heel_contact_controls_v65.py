"""Matched availability/size crop controls; shifted regions are not negative truth."""
import argparse
import os
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image, ImageDraw
from heel_contact_infer_v64 import tensor, representations
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_videomae_checkpoint_v54 import bias_names
from heel_videomae_prepare_v54 import MODEL_SHA

VARIANTS = ('center', 'offset')
METHOD = dict(schema='heel-contact-controls-v65', variants=list(VARIANTS),
    availability='exact v64 176 windows; same 390 full-scene fallbacks',
    size='same square side as v64 ROI in each window',
    center='floor((640-side)/2), floor((360-side)/2)',
    offset='farthest of four native frame corners from v64 ROI center; lexicographic xy tie break',
    negative_region_truth=False, overlap_exclusion=False, contact_accuracy=None,
    physical_owner_accuracy=None, label_inputs=False, encoder_updates=0, new_pose_frames=0,
    temporal='same 16 native frames in original order; fixed box within window',
    offline_future_context=True, original_encoder_examples=352, verification_examples=4)


def valid_box(box):
    if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box): raise ValueError('Integer native square required')
    x, y, x1, y1 = box; side = x1-x
    if not 160 <= side <= 320 or y1-y != side or not 0 <= x < x1 <= 640 or not 0 <= y < y1 <= 360:
        raise ValueError('Bounded v64 square required')
    return side


def control_box(box, variant):
    side = valid_box(box)
    if variant == 'center': x, y = (640-side)//2, (360-side)//2
    elif variant == 'offset':
        center = np.asarray([(box[0]+box[2])/2, (box[1]+box[3])/2])
        corners = [(0, 0), (0, 360-side), (640-side, 0), (640-side, 360-side)]
        x, y = min(corners, key=lambda p: (-float(np.sum((np.asarray(p)+side/2-center)**2)), p))
    else: raise ValueError('Fixed control variant required')
    return [x, y, x+side, y+side]


def iou(a, b):
    valid_box(a); valid_box(b)
    area = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])**2+(b[2]-b[0])**2-area
    return area/union


def check_plan(out):
    plan = read(out/'method_plan.json')
    if plan['method'] != METHOD: raise ValueError('Frozen control method differs')
    for p, h in plan['protected'].items():
        if sha(Path(p)) != h: raise ValueError('Protected prior artifact changed')
    for n, h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n)) != h: raise ValueError('Sealed control code differs')
    return plan


def prepare(root, out):
    from heel_contact_control_compare_v65 import PROTOCOL
    prior = root/'data/derived/two_athlete/heel_contact_v64'; old = read(prior/'features/method_plan.json')
    protected = dict(old['protected'])
    for p, h in read(prior/'deployment_receipt.json')['copied'].items(): protected[str(root/p)] = h
    protected[str(prior/'deployment_receipt.json')] = sha(prior/'deployment_receipt.json')
    regions = read(prior/'features/regions.json'); mask = np.load(prior/'features/mask.npy', allow_pickle=False)
    if len(regions) != 566 or mask.shape != (566,) or mask.dtype != bool or int(mask.sum()) != 176: raise ValueError('Exact frozen availability required')
    controls = []
    for i, r in enumerate(regions):
        if r['index'] != i or bool(mask[i]) != r['available'] or r['key'] != old['tasks'][i]['key']: raise ValueError('Frozen geometry mapping differs')
        controls.append(dict(index=i, key=r['key'], source_group=r['source_group'], available=r['available'],
            original_bounds=r['bounds'], boxes={v: control_box(r['bounds'], v) for v in VARIANTS} if r['available'] else {},
            iou_with_candidate={v: iou(r['bounds'], control_box(r['bounds'], v)) for v in VARIANTS} if r['available'] else {}))
    out.mkdir(parents=True, exist_ok=True); write(out/'comparison_protocol.json', PROTOCOL)
    write(out/'method_plan.json', dict(method=METHOD, tasks=old['tasks'], controls=controls, protected=protected,
        runtime=old['runtime'], runtime_video_code_sha256=old['runtime_video_code_sha256'], model_folder=old['model_folder'],
        global_features=old['global_features'], global_sha256=old['global_sha256'], mask_path=str(prior/'features/mask.npy'),
        code_sha256={n: sha(Path(__file__).with_name(n)) for n in ('heel_contact_controls_v65.py', 'heel_contact_control_compare_v65.py', 'heel_contact_infer_v64.py', 'heel_videomae_checkpoint_v54.py')}))
    check_plan(out); print(dict(prepared=True, windows=566, available=176, new_encoder_examples_expected=356, label_inputs=False), flush=True)


def infer(out):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8'); os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    import torch, torchvision
    plan = check_plan(out); mask = np.load(plan['mask_path'], allow_pickle=False)
    if sha(Path(plan['global_features'])) != plan['global_sha256']: raise ValueError('Global feature changed')
    global_features = np.load(plan['global_features'], allow_pickle=False); selected = np.flatnonzero(mask).tolist()
    folder = Path(plan['model_folder']); runtime = Path(plan['runtime'])
    if sha(folder/'pytorch_model.bin') != MODEL_SHA or sha(runtime/'transformers/models/videomae/modeling_videomae.py') != plan['runtime_video_code_sha256']:
        raise ValueError('Frozen encoder changed')
    sys.path.insert(0, str(runtime))
    import transformers
    from transformers import VideoMAEConfig, VideoMAEForVideoClassification
    torch.set_num_threads(4); torch.manual_seed(2700); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False; torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available(): raise ValueError('Configured GPU runtime required')
    processor=read(folder/'preprocessor_config.json'); mean=processor['image_mean']; std=processor['image_std']
    write(out/'inference_plan.json', dict(method_sha256=sha(out/'method_plan.json'), torch=torch.__version__,
        torchvision=torchvision.__version__, transformers=transformers.__version__, numpy=np.__version__,
        device=torch.cuda.get_device_name(), batch_size=2, fp32=True, tf32=False, selected=selected,
        encoder_updates=0, label_inputs=False, runtime_video_code_sha256=plan['runtime_video_code_sha256']))
    model=None; new=0; records={}; cache=out/'cache'; cache.mkdir(exist_ok=True)
    for variant in VARIANTS:
        crop=global_features.copy()
        for start in range(0,len(selected),2):
            indices=selected[start:start+2]; path=cache/f'{variant}_{start:04d}.npy'; metadata=path.with_suffix('.json')
            if not metadata.exists():
                if model is None:
                    config=VideoMAEConfig.from_json_file(folder/'config.json'); config._attn_implementation='sdpa'
                    if (config.hidden_size,config.num_frames,config.num_labels)!=(768,16,174) or not config.use_mean_pooling: raise ValueError('Expected architecture differs')
                    model=VideoMAEForVideoClassification(config)
                    state,_=bias_names(torch.load(folder/'pytorch_model.bin',map_location='cpu',weights_only=True))
                    model.load_state_dict(state,strict=True); model.eval().requires_grad_(False).cuda()
                batch=torch.stack([tensor(plan['tasks'][i],plan['controls'][i]['boxes'][variant],mean,std) for i in indices]).cuda()
                def encode():
                    with torch.inference_mode(): raw=model.fc_norm(model.videomae(pixel_values=batch).last_hidden_state.mean(1)).cpu().numpy()
                    norm=np.linalg.norm(raw,axis=1,keepdims=True)
                    if not np.isfinite(raw).all() or (norm<=0).any(): raise ValueError('Finite nonzero vectors required')
                    return (raw/norm).astype(np.float32)
                torch.cuda.synchronize(); began=time.perf_counter(); values=encode(); torch.cuda.synchronize(); elapsed=time.perf_counter()-began
                new+=len(indices); error=None; verification=0
                if start==0:
                    repeated=encode(); new+=len(indices); verification=len(indices); error=float(np.abs(values-repeated).max())
                    if error>1e-5: raise ValueError('Repeated control forward differs')
                save_array(path,values)
                write(metadata,dict(inference_plan_sha256=sha(out/'inference_plan.json'),variant=variant,indices=indices,
                    array_sha256=sha(path),forward_s=elapsed,verification_examples=verification,repeat_max_abs_error=error))
            r=read(metadata)
            if r['inference_plan_sha256']!=sha(out/'inference_plan.json') or r['variant']!=variant or r['indices']!=indices or r['array_sha256']!=sha(path): raise ValueError('Control cache identity differs')
            values=np.load(path,allow_pickle=False)
            if values.shape!=(len(indices),768) or not np.isfinite(values).all(): raise ValueError('Control shape differs')
            crop[indices]=values
            if start%64==0: print(dict(variant=variant,windows=start+len(indices),encoder_examples_this_run=new),flush=True)
        representations(global_features,crop,mask); save_array(out/f'{variant}.npy',crop)
        first=read(cache/f'{variant}_0000.json')
        records[variant]=dict(array_sha256=sha(out/f'{variant}.npy'),repeat_max_abs_error=first['repeat_max_abs_error'],verification_examples=first['verification_examples'])
    save_array(out/'mask.npy',mask)
    write(out/'feature_receipt.json',dict(inference_plan_sha256=sha(out/'inference_plan.json'),variants=records,
        mask_sha256=sha(out/'mask.npy'),original_encoder_examples=352,verification_examples=4,total_encoder_examples=356,
        encoder_updates=0,new_pose_frames=0,label_inputs=False,negative_region_truth=False,
        cache={p.name:sha(p) for p in cache.iterdir() if p.is_file()}))
    print(dict(complete=True,encoder_examples_this_run=new,encoder_updates=0),flush=True)


def preview(out):
    plan=check_plan(out); selected=[]; outputs={}
    for group in sorted({c['source_group'] for c in plan['controls']}):
        rows=[c for c in plan['controls'] if c['source_group']==group and c['available']]
        if rows: selected.append(rows[len(rows)//2])
    for page in range(0,len(selected),4):
        canvas=Image.new('RGB',(996,46+4*420),'white'); d=ImageDraw.Draw(canvas)
        d.text((8,10),'Matched crop sizes / same available windows / shifted boxes are NOT negative truth',fill='black')
        for row,c in enumerate(selected[page:page+4]):
            top=46+row*420; t=plan['tasks'][c['index']]; f=t['frames'][8]
            if sha(Path(f['image']))!=f['image_sha256']: raise ValueError('Preview source changed')
            d.text((8,top),c['key'],fill='black')
            with Image.open(f['image']) as im: original=im.convert('RGB')
            boxes=[c['original_bounds'],c['boxes']['center'],c['boxes']['offset']]
            for j,box in enumerate(boxes):
                im=original.copy(); ImageDraw.Draw(im).rectangle(box,outline='yellow',width=3)
                canvas.paste(im.resize((320,180)),(8+332*j,top+24))
                crop=original.crop(box); crop.thumbnail((160,160)); canvas.paste(crop,(8+332*j,top+226))
                label=('candidate','scene center','offset corner')[j]; overlap=1. if j==0 else c['iou_with_candidate'][VARIANTS[j-1]]
                d.text((8+332*j,top+207),label+f' | IoU={overlap:.3f}',fill='black')
        p=out/f'control_preview_{page//4+1:02d}.png'
        if p.exists(): raise ValueError('Preserve prior preview')
        canvas.save(p); outputs[p.name]=sha(p)
    write(out/'preview_receipt.json',dict(outputs=outputs,indices=[c['index'] for c in selected],selection_by_labels=False,selection_by_model_scores=False,negative_region_truth=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU')); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--action',choices=('prepare','infer','preview'),required=True); a=p.parse_args()
    prepare(a.root,a.output) if a.action=='prepare' else {'infer':infer,'preview':preview}[a.action](a.output)
