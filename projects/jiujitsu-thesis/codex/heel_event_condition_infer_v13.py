"""Frozen official CTD models, identical shared RGB, torso-only counterfactual input controls."""
import argparse
import os
from pathlib import Path
import hashlib
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_condition_v13 import ARMS,ARCHITECTURES,SETTINGS,conditions,shared_box
from heel_event_rotation_infer_v10 import BASE
from buctd_core import COMMIT,WEIGHTS,verify_weight,vendor_api,prepare_inputs,infer as model_infer

SOURCE = BASE/'heel_event_fallback_v12'
VENDOR = BASE/'vendor/BUCTD'
RUNTIME = BASE/'runtime/buctd_v1'


def prepare(output):
    prior = read(SOURCE/'inference/plan.json')
    protected = dict(prior['protected'])
    for path in sorted(SOURCE.rglob('*')):
        if path.is_file():
            protected[str(path)] = sha(path)
    manifest = read(VENDOR/'vendor_manifest.json')
    if manifest['commit']!=COMMIT:
        raise ValueError('Wrong official vendor manifest')
    protected[str(VENDOR/'vendor_manifest.json')] = sha(VENDOR/'vendor_manifest.json')
    for name,digest in manifest['files'].items():
        path = VENDOR/name
        if sha(path)!=digest:
            raise ValueError('Official vendor source changed')
        protected[str(path)] = digest
    models = {}
    for arch in ARCHITECTURES:
        path = BASE/'models/buctd_v1'/WEIGHTS[arch][0]
        models[arch] = dict(path=str(path),sha256=verify_weight(path,arch))
        protected[str(path)] = models[arch]['sha256']
    tasks = []
    excluded = []
    for e in prior['tasks']:
        task = e['task']
        path = SOURCE/'inference/cache'/(task['key']+'.json')
        source = read(path)
        if not source['selected_people']:
            excluded.append(dict(key=task['key'],reason='no_current_selected_pair'))
            continue
        xy,valid = conditions(source['selected_people'],'own_torso')
        box = shared_box(source['selected_people'])
        tasks.append(dict(task=task,people=source['selected_people'],shared_box=box,
                          current_torso_xy=xy.tolist(),current_torso_valid=valid.tolist(),
                          source_scope=source['scope'],source_cache_sha256=sha(path)))
    output.mkdir(parents=True,exist_ok=True)
    write(output/'plan.json',dict(tasks=tasks,excluded=excluded,models=models,protected=protected,settings=SETTINGS,
          source_frames=112,eligible_pair_frames=len(tasks),vendor_commit=COMMIT,runtime=str(RUNTIME),
          prior_failures_seen=True,conditions_fixed_before_new_outputs=True,independent_test=False,
          hypotheses=['torso conditions change generated knee/ankle outputs on identical RGB',
                      'changing person condition routes outputs, not proof of correct anatomy'],
          lower_prompts=0,manual_boxes=0,model_training_steps=0,
          code_sha256={n:sha(Path(__file__).with_name(n)) for n in
                       ('heel_event_condition_v13.py','heel_event_condition_infer_v13.py','buctd_core.py')}))
    return read(output/'plan.json')


def infer(output):
    plan = prepare(output)
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:
            raise ValueError('Prior artifact modified')
    pending = [(arch,e,arm) for arch in ARCHITECTURES for e in plan['tasks'] for arm in ARMS
               if not (output/'cache'/arch/(e['task']['key']+'_'+arm+'.json')).exists()]
    actual_forwards = 0
    metadata = output/'runtime_receipt.json'
    if pending:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        import torch
        import cv2
        if not torch.cuda.is_available():
            raise ValueError('Use existing GPU tracking runtime; no CPU fallback experiment')
        torch.manual_seed(1317)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        write(metadata,dict(torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__,
                            device=torch.cuda.get_device_name(0),tf32=False,cudnn_deterministic=True,
                            dtype='float32',training_steps=0))
    manifests = []
    plan_sha = sha(output/'plan.json')
    for arch in ARCHITECTURES:
        folder = output/'cache'/arch
        folder.mkdir(parents=True,exist_ok=True)
        model = api = None
        calls = [0]
        hook = None
        for i,e in enumerate(plan['tasks']):
            task = e['task']
            rgb = None
            for arm in ARMS:
                path = folder/(task['key']+'_'+arm+'.json')
                if not path.exists():
                    if model is None:
                        api = vendor_api(VENDOR,RUNTIME,arch)
                        model = api[4].get_pose_net(api[0],is_train=False)
                        state = torch.load(plan['models'][arch]['path'],map_location='cpu',weights_only=True)
                        if not isinstance(state,dict) or not state or not all(isinstance(v,torch.Tensor) for v in state.values()):
                            raise ValueError('Tensor-only original checkpoint required')
                        model.load_state_dict(state,strict=True)
                        model = model.cuda().eval()
                        def counted(module,inputs,outputs):
                            calls[0] += 1
                        hook = model.register_forward_hook(counted)
                    if rgb is None:
                        if sha(Path(task['image']))!=task['image_sha256']:
                            raise ValueError('Native current image changed')
                        bgr = cv2.imdecode(np.fromfile(task['image'],np.uint8),cv2.IMREAD_COLOR)
                        if bgr is None or bgr.shape!=(360,640,3):
                            raise ValueError('Current RGB frame shape')
                        rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                    xy,valid = conditions(e['people'],arm)
                    boxes = np.asarray([e['shared_box']]*2)
                    inputs = prepare_inputs(rgb,boxes,xy,valid,api,arch)
                    tensors = inputs[0]
                    if not np.array_equal(tensors[0,:3],tensors[1,:3]):
                        raise ValueError('Paired RGB must be byte-identical')
                    if inputs[3][:,13:].any() or inputs[4][:,13:].any():
                        raise ValueError('Lower joint leaked into official prompt/flip input')
                    if arm=='blank' and tensors[:,3:].any():
                        raise ValueError('Blank control condition is nonempty')
                    before = calls[0]
                    prediction = model_infer(model,inputs,api)
                    used = calls[0]-before
                    actual_forwards += used
                    if used!=2 or prediction['model_forwards']!=used:
                        raise ValueError('Original plus flip forward count mismatch')
                    write(path,dict(task=task,architecture=arch,arm=arm,prediction=prediction,
                          rgb_tensor_sha256=[hashlib.sha256(v[:3].tobytes()).hexdigest() for v in tensors],
                          condition_tensor_sha256=[hashlib.sha256(v[3:].tobytes()).hexdigest() for v in tensors],
                          condition_xy=xy.tolist(),condition_valid=valid.tolist(),shared_box=e['shared_box'],
                          plan_sha256=plan_sha,model_sha256=plan['models'][arch]['sha256'],
                          new_model_forwards=used,person_rgb_examples=used*2,training_steps=0))
                record = read(path)
                if record['task']!=task or record['architecture']!=arch or record['arm']!=arm or record['plan_sha256']!=plan_sha:
                    raise ValueError('Wrong conditional inference cache')
                manifests.append(dict(architecture=arch,key=task['key'],arm=arm,sha256=sha(path)))
            if (i+1)%8==0 or i+1==len(plan['tasks']):
                print(f'{arch}: {i+1}/{len(plan["tasks"])} frames; new paired forwards {actual_forwards}',flush=True)
        if hook is not None:
            hook.remove()
            del model
            torch.cuda.empty_cache()
    records = [read(output/'cache'/r['architecture']/(r['key']+'_'+r['arm']+'.json')) for r in manifests]
    write(output/'receipt.json',dict(cache=manifests,eligible_pair_frames=len(plan['tasks']),
          original_new_model_forwards=sum(r['new_model_forwards'] for r in records),
          original_person_rgb_examples=sum(r['person_rgb_examples'] for r in records),
          original_forward_batch_size=2,plan_sha256=plan_sha,runtime_receipt_sha256=sha(metadata),
          architectures=list(ARCHITECTURES),conditions=list(ARMS),training_steps=0,independent_accuracy=None,
          measurements_enabled=False,production_alerts=0))
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:
            raise ValueError('Previous artifact changed')
    print(dict(new_paired_model_forwards_this_run=actual_forwards,new_person_rgb_examples_this_run=actual_forwards*2,
               training_steps=0,independent_accuracy=None))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    if args.prepare_only:
        prepare(args.output)
    else:
        args.output.mkdir(parents=True,exist_ok=True)
        lock = args.output/'.running.lock'
        with lock.open('x') as file:
            file.write('shared RGB conditional generation')
        try:
            infer(args.output)
        finally:
            lock.unlink()
