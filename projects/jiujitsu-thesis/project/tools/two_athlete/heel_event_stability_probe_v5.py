"""Frozen RGB perturbation probe with resumable caches and no optimizer/answers."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_event_stability_v5 import VARIANTS, SETTINGS, select_windows, transform, statistics, prioritize

ROOT = Path('D:/Assign/JIUJITSU')
REFERENCE = ROOT / 'data/derived/two_athlete/heel_event_reference_v4'
CODE = ('heel_event_stability_v5.py','heel_event_stability_probe_v5.py')


def prepare(output):
    stage = Path(__file__).resolve().parent
    manifest = read(REFERENCE / 'private_manifest.json')
    windows = select_windows(read(REFERENCE / 'inputs/windows.json'))
    if len(windows) != 24:
        raise ValueError('Expected six cases / four windows')
    protected = dict(read(REFERENCE / 'inputs/plan.json')['protected_before'])
    for folder in ('review_v2','private_predictions','evaluation_pending'):
        for path in sorted((REFERENCE / folder).rglob('*')):
            if path.is_file():
                protected[str(path)] = sha(path)
    for name in ('private_manifest.json','inputs/receipt.json','features/receipt.json','deployment_receipt.json'):
        protected[str(REFERENCE / name)] = sha(REFERENCE / name)
    plan = dict(settings=SETTINGS, variants=list(VARIANTS), windows=windows,
                reference_input_receipt_sha256=sha(REFERENCE / 'inputs/receipt.json'),
                reference_feature_receipt_sha256=sha(REFERENCE / 'features/receipt.json'),
                model_lock=manifest['lock']['models'], protected=protected,
                code_sha256={name:sha(stage/name) for name in CODE},
                encoder_sha256=read(REFERENCE/'inputs/plan.json')['cnn_model_sha256'],
                no_new_ground_truth=True, no_optimizer=True, safe_to_train_from_queue=False,
                papers=[dict(url='https://arxiv.org/abs/1903.12261',application='common-corruption evaluation principle only; not ImageNet-C reproduction'),
                        dict(url='https://arxiv.org/abs/1612.01474',application='uncertainty motivation only; not a calibrated deep ensemble')])
    output.mkdir(parents=True,exist_ok=True)
    write(output/'plan.json',plan)
    return plan


def run(output):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    import torchvision
    from torchvision.models.video import r3d_18, R3D_18_Weights
    from heel_hook_regions_probe_v1 import letterbox
    from heel_hook_rgb_tiles_v1 import TILES
    from heel_hook_rgb_probe_v1 import save_array
    from heel_hook_event_model_v1 import EventHead
    from youtube_event_coarse_control_v3 import CoarseUniformHead
    plan = prepare(output)
    for path, digest in plan['protected'].items():
        if sha(Path(path)) != digest:
            raise ValueError('Protected model or reference changed')
    for folder in ('inputs','features'):
        for name,digest in read(REFERENCE/folder/'receipt.json')['files'].items():
            if sha(REFERENCE/folder/name) != digest:
                raise ValueError('Reference artifact changed')
    encoder_path = ROOT / 'data/derived/two_athlete/models/r3d18_kinetics400_v1/r3d_18-b3b3357e.pth'
    if sha(encoder_path) != plan['encoder_sha256']:
        raise ValueError('Encoder changed')
    torch.manual_seed(20261005)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    runtime = dict(torch=torch.__version__,torchvision=torchvision.__version__,device=device,
                   device_name=torch.cuda.get_device_name() if device=='cuda' else 'CPU',
                   plan_sha256=sha(output/'plan.json'))
    write(output/'runtime.json',runtime)
    cache = output/'cache'
    cache.mkdir(exist_ok=True)
    all_windows = read(REFERENCE/'inputs/windows.json')
    positions = {w['key']:i for i,w in enumerate(all_windows)}
    original = np.load(REFERENCE/'features/raw_seven_views.npy',allow_pickle=False)
    indexes = {c:read(REFERENCE/'inputs'/c/'rgb_index.json') for c in {w['clip'] for w in plan['windows']}}

    @lru_cache(maxsize=64)
    def frame(case,index):
        row = indexes[case][str(index)]
        path = REFERENCE/'inputs'/case/row['file']
        if sha(path) != row['sha256']:
            raise ValueError('Native RGB changed')
        with Image.open(path) as image:
            result = np.asarray(image.convert('RGB')).copy()
        if result.shape != (360,640,3):
            raise ValueError('Reference frame shape')
        return result

    def batch(window,variant=None):
        frames = np.stack([frame(window['clip'],i) for i in window['native_indices']])
        if variant is not None:
            frames = transform(frames,variant)
        tensor = torch.from_numpy(frames).permute(0,3,1,2)
        weights = R3D_18_Weights.KINETICS400_V1
        return torch.stack([letterbox(tensor,weights),*[letterbox(tensor[:,:,y1:y2,x1:x2],weights) for x1,y1,x2,y2 in TILES]])

    encoder = None
    examples = 0
    manifest = []
    encoded_variants = {v:[] for v in VARIANTS}
    start = time.perf_counter()
    for ordinal,window in enumerate(plan['windows']):
        for variant in VARIANTS:
            path = cache/(window['key']+'_'+variant+'.npz')
            expected = dict(key=window['key'],variant=variant,runtime_sha256=sha(output/'runtime.json'))
            if not path.exists():
                if encoder is None:
                    encoder = r3d_18(weights=None)
                    encoder.load_state_dict(torch.load(encoder_path,map_location='cpu',weights_only=True),strict=True)
                    encoder.fc = torch.nn.Identity()
                    encoder.eval().requires_grad_(False).to(device)
                with torch.inference_mode():
                    encoded = encoder(batch(window,variant).to(device)).cpu().numpy()
                if encoded.shape != (7,512) or not np.isfinite(encoded).all() or np.any(np.linalg.norm(encoded,axis=1)<=0):
                    raise ValueError('Invalid encoded views')
                partial = path.with_suffix('.partial')
                with partial.open('wb') as file:
                    np.savez_compressed(file,features=encoded,metadata=np.array(json.dumps(expected,sort_keys=True)))
                    file.flush()
                    os.fsync(file.fileno())
                os.replace(partial,path)
                examples += 7
            with np.load(path,allow_pickle=False) as cached:
                encoded = cached['features']
                metadata = json.loads(str(cached['metadata']))
            if metadata != expected:
                raise ValueError('Cache provenance changed')
            encoded_variants[variant].append(encoded)
            manifest.append(dict(key=window['key'],variant=variant,sha256=sha(path)))
        if (ordinal+1)%4==0:
            print(f'Completed {ordinal+1}/24 windows; new encoder examples {examples}',flush=True)
    identity_error = None
    if encoder is not None:
        with torch.inference_mode():
            identity = encoder(batch(plan['windows'][0]).to(device)).cpu().numpy()
        examples += 7
        identity_error = float(np.max(np.abs(identity-original[positions[plan['windows'][0]['key']]])))
        if identity_error > 1e-5:
            raise ValueError('Original pixel / transform pipeline does not reproduce frozen feature')
    encoded_variants = {v:np.stack(a) for v,a in encoded_variants.items()}
    selected_original = original[[positions[w['key']] for w in plan['windows']]]
    arrays = {'original':selected_original,**encoded_variants}
    for name,array in arrays.items():
        save_array(output/(name+'.npy'),array.astype(np.float32))
    feature_record = dict(cache=manifest,files={name+'.npy':sha(output/(name+'.npy')) for name in arrays},
                          original_encoder_examples=examples,identity_max_absolute_error=identity_error,
                          encoder_training_steps=0,wall_s=time.perf_counter()-start,
                          runtime_sha256=sha(output/'runtime.json'))
    if (output/'feature_receipt.json').exists():
        prior = read(output/'feature_receipt.json')
        if prior['cache'] != manifest or prior['files'] != feature_record['files']:
            raise ValueError('Completed feature receipt differs')
    else:
        write(output/'feature_receipt.json',feature_record)
    summaries, results = {}, {}
    for arm,info in plan['model_lock'].items():
        checkpoint = Path(info['path'])
        if sha(checkpoint) != info['sha256']:
            raise ValueError('Locked head changed')
        model = CoarseUniformHead().eval() if arm=='coarse_uniform' else EventHead(512).eval()
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['purpose'] != 'AI_weak_development_pilot_not_validated_detector':
            raise ValueError('Wrong model purpose')
        model.load_state_dict(state['model'],strict=True)
        results[arm] = {}
        for name,array in arrays.items():
            global_features = torch.from_numpy(array[:,0]/np.linalg.norm(array[:,0],axis=1,keepdims=True))
            with torch.inference_mode():
                logits = model(global_features,torch.from_numpy(array[:,1:]))[0] if arm=='coarse_uniform' else model(global_features[:,None])[:,0]
                scores = torch.sigmoid(logits).numpy()[:,1]
            results[arm][name] = [float(p) for p in scores]
        prior_rows = {r['key']:r['weak_grip_score'] for r in read(REFERENCE/'private_predictions'/(arm+'_windows.json'))}
        if any(abs(results[arm]['original'][i]-prior_rows[w['key']])>1e-6 for i,w in enumerate(plan['windows'])):
            raise ValueError('Original model scoring differs')
        summaries[arm] = {v:statistics(results[arm]['original'],results[arm][v]) for v in VARIANTS}
    diagnostics = []
    for i,window in enumerate(plan['windows']):
        changes = {arm:max(abs(rows[v][i]-rows['original'][i]) for v in VARIANTS) for arm,rows in results.items()}
        disagreement = max(abs(results['coarse_uniform'][v][i]-results['global_baseline'][v][i]) for v in ('original',*VARIANTS))
        diagnostics.append(dict(key=window['key'],case=window['clip'],source_group=window['source_group'],
              source_center_s=window['source_center_s'],clip_center_s=(window['start_s']+window['end_s'])/2,
              max_change=changes,max_model_score_disagreement=disagreement,
              diagnostic_priority=max(*changes.values(),disagreement),
              original_feature_sha256=sha(REFERENCE/'features/raw_seven_views.npy')))
    write(output/'scores.json',results)
    write(output/'summary.json',dict(models=summaries,selected_windows=24,variants=3,source_groups=5,
          original_scoring_reproduced=True,event_accuracy=None,independent_ground_truth=False,
          diagnostic_priority_is_not_injury_risk=True,model_training_steps=0,production_alerts=0,
          candidate_promoted=False,reference_reviews_unchanged=True))
    write(output/'investigation_queue.json',prioritize(diagnostics))
    for path,digest in plan['protected'].items():
        if sha(Path(path)) != digest:
            raise ValueError('Prior reference/model altered')
    print(dict(selected_windows=24,new_encoder_examples_this_run=examples,new_optimizer_steps=0,
               accuracy=None,alerts=0,identity_error_this_run=identity_error))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    lock = args.output/'.running.lock'
    with lock.open('x') as file:
        file.write(str(os.getpid()))
    try:
        run(args.output)
    finally:
        lock.unlink()
