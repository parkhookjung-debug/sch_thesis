"""Post-hoc raw-heatmap audit of identical-input decoding exception; original outputs preserved."""
import argparse
import os
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_condition_v13 import conditions
from heel_event_condition_infer_v13 import VENDOR,RUNTIME
from buctd_core import vendor_api,prepare_inputs,infer,FLIP_PAIRS


def audit(phase):
    output = phase/'numerical_audit'
    output.mkdir(exist_ok=True)
    if (output/'receipt.json').exists():
        receipt = read(output/'receipt.json')
        for n,h in receipt['files'].items():
            if sha(output/n)!=h:
                raise ValueError('Audit cache changed')
        print(dict(new_model_forwards_this_run=0,cached_numerical_audit=True))
        return
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    import cv2
    plan = read(phase/'inference/plan.json')
    source = read(phase/'analysis/samples.json')
    exceptions = [r for r in source if r['architecture']=='prenet' and r['counterfactual']['blank_repeated_slot_max_difference_px']>1e-4]
    if len(exceptions)!=1:
        raise ValueError('This targeted diagnostic expects the one observed exception')
    task = exceptions[0]['task']
    entry = next(e for e in plan['tasks'] if e['task']==task)
    original_path = phase/'inference/cache/prenet'/(task['key']+'_blank.json')
    original = read(original_path)
    protected_original = sha(original_path)
    if sha(Path(plan['models']['prenet']['path']))!=plan['models']['prenet']['sha256']:
        raise ValueError('Model checkpoint changed')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    api = vendor_api(VENDOR,RUNTIME,'prenet')
    model = api[4].get_pose_net(api[0],is_train=False)
    state = torch.load(plan['models']['prenet']['path'],map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    model = model.cuda().eval()
    raw = []
    hook = model.register_forward_hook(lambda m,i,o:raw.append(o.detach().cpu().numpy().copy()))
    if sha(Path(task['image']))!=task['image_sha256']:
        raise ValueError('Source image changed')
    bgr = cv2.imdecode(np.fromfile(task['image'],np.uint8),cv2.IMREAD_COLOR)
    xy,valid = conditions(entry['people'],'blank')
    inputs = prepare_inputs(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),np.asarray([entry['shared_box']]*2),xy,valid,api,'prenet')
    prediction = infer(model,inputs,api)
    hook.remove()
    if len(raw)!=2 or prediction['input_sha256']!=original['prediction']['input_sha256']:
        raise ValueError('Audit must reproduce the same two identical inputs')
    flipped = api[2].flip_back(raw[1].copy(),FLIP_PAIRS).copy()
    flipped[:,:,:,1:] = flipped[:,:,:,0:-1].copy()
    averaged = (raw[0]+flipped)*np.float32(.5)
    joint = 14
    maps = averaged[:,joint]
    peaks = [np.unravel_index(int(np.argmax(h)),h.shape) for h in maps]
    sites = sorted(set(peaks))
    site_values = [[float(h[point]) for point in sites] for h in maps]
    max_delta = float(np.abs(maps[0]-maps[1]).max())
    decoded = np.asarray(prediction['xy'])
    record = dict(key=task['key'],architecture='prenet',arm='blank',target_joint=joint,
         original_result_sha256=protected_original,original_input_hashes=original['prediction']['input_sha256'],
         new_model_forwards=2,new_person_rgb_examples=4,diagnosis_selected_after_results=True,
         averaged_joint_pair_max_difference=max_delta,argmax_yx=[list(map(int,p)) for p in peaks],
         values_at_both_peak_sites=site_values,
         decoded_slot_joint_difference_px=float(np.linalg.norm(decoded[0,joint]-decoded[1,joint])),
         decoded_repeat_matches_original=prediction['xy']==original['prediction']['xy'],
         near_tied_argmax_observed=len(sites)>1 and max_delta<=1e-6 and all(max(v)-min(v)<=1e-6 for v in site_values),
         repeated_prediction=prediction,independent_accuracy=None,training_steps=0,
         code_sha256=sha(Path(__file__)))
    np.savez_compressed(output/'raw_heatmaps_joint14.npz',normal=raw[0][:,joint],flipped=flipped[:,joint],averaged=maps)
    write(output/'summary.json',record)
    if sha(original_path)!=protected_original:
        raise ValueError('Original inference output modified')
    write(output/'receipt.json',dict(files={n:sha(output/n) for n in ('summary.json','raw_heatmaps_joint14.npz')},
          original_unchanged=True,original_model_forwards=2,training_steps=0))
    print({k:v for k,v in record.items() if k not in ('repeated_prediction','original_input_hashes','code_sha256')})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',type=Path,required=True)
    audit(parser.parse_args().phase)
