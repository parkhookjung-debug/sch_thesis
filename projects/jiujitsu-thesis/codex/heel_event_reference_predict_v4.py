"""Locked candidate scores kept outside blind reviewer payload; no new training."""
import argparse
from pathlib import Path
import numpy as np
import torch
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_hook_event_model_v1 import EventHead
from heel_hook_event_learning_v1 import safe_notifications
from youtube_event_coarse_control_v3 import CoarseUniformHead


def predict(phase):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    feature_folder=phase/'features'
    receipt=read(feature_folder/'receipt.json')
    for name,digest in receipt['files'].items():
        if sha(feature_folder/name)!=digest:raise ValueError('Frozen review features changed')
    if read(feature_folder/'plan.json')['input_receipt_sha256']!=sha(phase/'inputs/receipt.json'):
        raise ValueError('Wrong review features')
    windows=read(phase/'inputs/windows.json')
    manifest=read(phase/'private_manifest.json')
    global_features=torch.from_numpy(np.load(feature_folder/'global_rgb.npy',allow_pickle=False))
    coarse=torch.from_numpy(np.load(feature_folder/'raw_seven_views.npy',allow_pickle=False)[:,1:])
    output=phase/'private_predictions'
    output.mkdir(exist_ok=True)
    aggregate={}
    for arm,model_info in manifest['lock']['models'].items():
        checkpoint=Path(model_info['path'])
        if sha(checkpoint)!=model_info['sha256']:raise ValueError('Locked candidate changed')
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['purpose']!='AI_weak_development_pilot_not_validated_detector':raise ValueError('Wrong candidate purpose')
        model=CoarseUniformHead().eval() if arm=='coarse_uniform' else EventHead(512).eval()
        model.load_state_dict(state['model'],strict=True)
        with torch.inference_mode():
            logits=model(global_features,coarse)[0] if arm=='coarse_uniform' else model(global_features[:,None])[:,0]
            probabilities=torch.sigmoid(logits).numpy()
        if safe_notifications(probabilities,calibrated=False,event_model_trained=True)['notifications']:
            raise ValueError('Uncalibrated scores became alerts')
        rows=[dict(key=w['key'],case=w['clip'],source_center_s=w['source_center_s'],
                   weak_grip_score=float(p[1]),calibrated=False,tap_score=None,notifications=[])
              for w,p in zip(windows,probabilities)]
        write(output/(arm+'_windows.json'),rows)
        aggregate[arm]={c['id']:max(r['weak_grip_score'] for r in rows if r['case']==c['id']) for c in manifest['clips']}
    write(output/'clip_scores.json',aggregate)
    write(output/'receipt.json',dict(model_lock=manifest['lock']['models'],feature_receipt_sha256=sha(feature_folder/'receipt.json'),
          clips=6,windows=len(windows),new_optimizer_steps=0,independent_accuracy=None,
          production_alerts=0,reviewer_payload_contains_scores=False,code_sha256=sha(Path(__file__))))
    print('Two fixed candidates scored112windows; scores withheld from reviewer page; training0/alerts0')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',type=Path,required=True)
    predict(parser.parse_args().phase)
