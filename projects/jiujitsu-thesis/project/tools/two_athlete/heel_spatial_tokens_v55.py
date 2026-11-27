"""Pose-independent spatial token bank from the unchanged frozen temporal encoder."""
import argparse
import inspect
import os
from pathlib import Path
import sys
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_hook_rgb_probe_v1 import save_array
from heel_videomae_infer_v54 import tensor
from heel_videomae_checkpoint_v54 import bias_names


def tile_indices():
    # 32px tiles intersecting the visible [49,175) strip of letterbox224.
    return [r*7+c for r in range(1,6) for c in range(7)]


def pool_tokens(hidden):
    if hidden.ndim!=3 or tuple(hidden.shape[1:])!=(1568,768):
        raise ValueError('Expected 8 temporal tubelets and 14x14 spatial tokens')
    b=hidden.shape[0]
    return hidden.reshape(b,8,14,14,768).mean(1).reshape(b,7,2,7,2,768).mean((2,4)).reshape(b,49,768)[:,tile_indices()]


def prepare(root,out):
    base=root/'data/derived/two_athlete/heel_videomae_v54';features=base/'features'
    method=read(features/'method_plan.json');protected=dict(method['protected'])
    deployment=read(base/'deployment_receipt.json')
    for n,h in deployment['copied'].items():
        if sha(root/n)!=h:raise ValueError('Deployed v54 changed')
        protected[str(root/n)]=h
    protected[str(base/'deployment_receipt.json')]=sha(base/'deployment_receipt.json')
    out.mkdir(parents=True,exist_ok=True)
    write(out/'method_plan.json',dict(schema='heel-spatial-tokens-v55',tasks=method['tasks'],protected=protected,
        previous_features=str(features),runtime=method['runtime'],model=str(features/method['model']),
        model_sha256=method['model_sha256'],runtime_video_code_sha256=method['runtime_video_code_sha256'],
        tile_indices=tile_indices(),feature_shape=[566,35,768],encoder_updates=0,
        human_label_inputs=False,new_human_labels=False,contact_or_identity_labels=False,
        scope='same offline temporal encoder; no pose crop, no additional zoom/resolution, no ownership inference',
        pooling='time-mean contextual tokens, 2x2 patch mean, pretrained fc_norm and tile L2 norm',
        code_sha256={n:sha(Path(__file__).with_name(n)) for n in
            ('heel_spatial_tokens_v55.py','heel_videomae_infer_v54.py','heel_videomae_checkpoint_v54.py')}))
    print(dict(prepared=True,windows=566,tiles_per_window=35,new_labels=0),flush=True)


def infer(out):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    import torch,torchvision
    plan=read(out/'method_plan.json')
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Prior input changed')
    for n,h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n))!=h:raise ValueError('Sealed code changed')
    runtime=Path(plan['runtime'])
    if sha(runtime/'transformers/models/videomae/modeling_videomae.py')!=plan['runtime_video_code_sha256'] or sha(Path(plan['model']))!=plan['model_sha256']:
        raise ValueError('Frozen encoder changed')
    sys.path.insert(0,str(runtime))
    import transformers
    from transformers import VideoMAEConfig,VideoMAEForVideoClassification
    torch.set_num_threads(4);torch.manual_seed(2700);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise ValueError('Configured GPU runtime required')
    previous=Path(plan['previous_features']);config=VideoMAEConfig.from_json_file(previous/'model/config.json')
    config._attn_implementation='sdpa';model=VideoMAEForVideoClassification(config)
    state,mapping=bias_names(torch.load(plan['model'],map_location='cpu',weights_only=True));model.load_state_dict(state,strict=True)
    model.eval().requires_grad_(False).cuda();processor=read(previous/'model/preprocessor_config.json')
    global_features=np.load(previous/'videomae_ordered.npy',allow_pickle=False)
    identity=dict(method_sha256=sha(out/'method_plan.json'),torch=torch.__version__,torchvision=torchvision.__version__,
        transformers=transformers.__version__,numpy=np.__version__,device=torch.cuda.get_device_name(),
        batch_size=2,fp32=True,tf32=False,strict_checkpoint_load=True,bias_mapping=mapping,
        model_module_sha256=sha(Path(inspect.getmodule(VideoMAEForVideoClassification).__file__)),encoder_updates=0,label_inputs=False)
    write(out/'inference_plan.json',identity);cache=out/'cache';cache.mkdir(exist_ok=True)
    parts=[];manifest=[];new=0
    def encode(batch):
        with torch.inference_mode():
            hidden=model.videomae(pixel_values=batch).last_hidden_state
            tiles=torch.nn.functional.normalize(model.fc_norm(pool_tokens(hidden)),dim=-1).cpu().numpy().astype(np.float32)
            pooled=torch.nn.functional.normalize(model.fc_norm(hidden.mean(1)),dim=-1).cpu().numpy().astype(np.float32)
        if tiles.shape!=(len(batch),35,768) or not np.isfinite(tiles).all():raise ValueError('Spatial token contract differs')
        return tiles,pooled
    for start in range(0,len(plan['tasks']),2):
        tasks=plan['tasks'][start:start+2];p=cache/(str(start).zfill(4)+'.npy');m=p.with_suffix('.json')
        if not m.exists():
            batch=torch.stack([tensor(t,'videomae_ordered',processor['image_mean'],processor['image_std']) for t in tasks]).cuda()
            tiles,pooled=encode(batch);new+=len(tasks)
            error=float(np.abs(pooled-global_features[start:start+len(tasks)]).max());repeat=None
            if error>1e-5:raise ValueError('Global feature replay against v54 differs')
            if start==0:
                check,_=encode(batch);new+=len(tasks);repeat=float(np.abs(tiles-check).max())
                if repeat>1e-5:raise ValueError('Spatial repeated forward differs')
            save_array(p,tiles)
            write(m,dict(inference_plan_sha256=sha(out/'inference_plan.json'),keys=[t['key'] for t in tasks],
                indices=[t['index'] for t in tasks],array_sha256=sha(p),global_replay_max_abs_error=error,
                repeat_max_abs_error=repeat,verification_examples=len(tasks) if start==0 else 0))
        r=read(m)
        if r['inference_plan_sha256']!=sha(out/'inference_plan.json') or r['keys']!=[t['key'] for t in tasks] or r['indices']!=[t['index'] for t in tasks] or sha(p)!=r['array_sha256']:
            raise ValueError('Cache mapping changed')
        a=np.load(p,allow_pickle=False)
        if a.shape!=(len(tasks),35,768) or not np.allclose(np.linalg.norm(a,axis=-1),1,atol=1e-5):raise ValueError('Unit tile features required')
        parts.append(a);manifest.append(dict(array=p.name,sha256=sha(p),metadata_sha256=sha(m),
            global_replay_max_abs_error=r['global_replay_max_abs_error']))
        if start%32==0 or start+len(tasks)==566:print(dict(windows=start+len(tasks),new_encoder_examples=new),flush=True)
    save_array(out/'tiles.npy',np.concatenate(parts))
    write(out/'feature_receipt.json',dict(inference_plan_sha256=sha(out/'inference_plan.json'),array_sha256=sha(out/'tiles.npy'),
        shape=[566,35,768],cache=manifest,global_replay_max_abs_error=max(r['global_replay_max_abs_error'] for r in manifest),
        original_encoder_examples=566,verification_encoder_examples=2,total_encoder_examples=568,
        encoder_updates=0,optimizer_steps=0,new_human_labels=0,contact_labels=False))
    print(dict(complete=True,encoder_examples_this_run=new,encoder_updates=0),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--action',choices=('prepare','infer'),required=True)
    a=p.parse_args();prepare(a.root,a.output) if a.action=='prepare' else infer(a.output)
