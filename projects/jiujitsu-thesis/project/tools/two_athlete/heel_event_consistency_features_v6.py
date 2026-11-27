"""Mirror only the90 observed weak windows; unknown/probe windows stay excluded."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_consistency_data_v6 import prepare,OLD


def run(phase):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    import torchvision
    from torchvision.models.video import r3d_18,R3D_18_Weights
    from heel_hook_regions_probe_v1 import letterbox
    from heel_hook_rgb_tiles_v1 import TILES
    from heel_hook_rgb_probe_v1 import save_array
    inputs=prepare(phase)
    plan=read(inputs/'plan.json')
    windows=read(inputs/'windows.json')
    folder=phase/'features';folder.mkdir(exist_ok=True)
    cache=folder/'cache';cache.mkdir(exist_ok=True)
    torch.manual_seed(20261005);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device='cuda' if torch.cuda.is_available() else 'cpu'
    write(folder/'plan.json',dict(input_receipt_sha256=sha(inputs/'receipt.json'),torch=torch.__version__,
          torchvision=torchvision.__version__,device=device,encoder_frozen=True,transformation='horizontal_flip_RGB',
          code_sha256=sha(Path(__file__)),extra_unknown_or_competition_windows=0))
    modelpath=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/models/r3d18_kinetics400_v1/r3d_18-b3b3357e.pth')
    if sha(modelpath)!=plan['encoder_sha256']:raise ValueError('Encoder changed')
    indexes={c:read(OLD/'inputs'/c/'rgb_index.json') for c in {w['clip'] for w in windows}}

    def batch(window,flip=True):
        frames=[]
        for index in window['native_indices']:
            row=indexes[window['clip']][str(index)]
            path=OLD/'inputs'/window['clip']/row['file']
            if sha(path)!=row['sha256']:raise ValueError('Native frame changed')
            with Image.open(path) as image:frames.append(np.asarray(image.convert('RGB')).copy())
        raw=np.stack(frames)
        if raw.shape!=(16,360,640,3):raise ValueError('Native16RGB contract')
        if flip:raw=np.ascontiguousarray(raw[:,:,::-1,:])
        tensor=torch.from_numpy(raw).permute(0,3,1,2)
        weights=R3D_18_Weights.KINETICS400_V1
        return torch.stack([letterbox(tensor,weights),*[letterbox(tensor[:,:,y1:y2,x1:x2],weights) for x1,y1,x2,y2 in TILES]])

    model=None;examples=0;arrays=[];manifest=[];start=time.perf_counter()
    for i,window in enumerate(windows):
        path=cache/(window['key']+'.npz')
        expected=dict(window=window,plan_sha256=sha(folder/'plan.json'))
        if not path.exists():
            if model is None:
                model=r3d_18(weights=None)
                model.load_state_dict(torch.load(modelpath,map_location='cpu',weights_only=True),strict=True)
                model.fc=torch.nn.Identity();model.eval().requires_grad_(False).to(device)
            with torch.inference_mode():encoded=model(batch(window).to(device)).cpu().numpy()
            if encoded.shape!=(7,512) or not np.isfinite(encoded).all() or np.any(np.linalg.norm(encoded,axis=1)<=0):raise ValueError('Encoded views')
            partial=path.with_suffix('.partial')
            with partial.open('wb') as file:
                np.savez_compressed(file,features=encoded,metadata=np.array(json.dumps(expected,sort_keys=True)))
                file.flush();os.fsync(file.fileno())
            os.replace(partial,path);examples+=7
        with np.load(path,allow_pickle=False) as cached:
            encoded=cached['features'];metadata=json.loads(str(cached['metadata']))
        if metadata!=expected:raise ValueError('Wrong mirror cache')
        arrays.append(encoded);manifest.append(dict(key=window['key'],sha256=sha(path)))
        if (i+1)%15==0:print(f'Mirrored observed windows{i+1}/90; new examples{examples}',flush=True)
    identity_error=None
    if model is not None:
        with torch.inference_mode():identity=model(batch(windows[0],False).to(device)).cpu().numpy()
        lookup={w['key']:i for i,w in enumerate(read(OLD/'inputs/windows.json'))}
        original=np.load(OLD/'features/raw_seven_views.npy',allow_pickle=False)[lookup[windows[0]['key']]]
        identity_error=float(np.max(np.abs(identity-original)));examples+=7
        if identity_error>1e-5:raise ValueError('Original encoder pipeline not reproduced')
    save_array(folder/'mirror_raw.npy',np.stack(arrays).astype(np.float32))
    record=dict(files={'mirror_raw.npy':sha(folder/'mirror_raw.npy'),'plan.json':sha(folder/'plan.json')},cache=manifest,
          original_encoder_examples=examples,identity_max_abs_error=identity_error,encoder_training_steps=0,
          feature_wall_s=time.perf_counter()-start,model_training_steps=0)
    if (folder/'receipt.json').exists():
        prior=read(folder/'receipt.json')
        if prior['files']!=record['files'] or prior['cache']!=manifest:raise ValueError('Frozen mirror features changed')
    else:write(folder/'receipt.json',record)
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Prior reference/model changed')
    print(dict(new_encoder_examples_this_run=examples,encoder_training_steps=0,identity_error_this_run=identity_error))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',type=Path,required=True);args=parser.parse_args()
    folder=args.phase/'features';folder.mkdir(parents=True,exist_ok=True);lock=folder/'.running.lock'
    with lock.open('x') as file:file.write(str(os.getpid()))
    try:run(args.phase)
    finally:lock.unlink()
