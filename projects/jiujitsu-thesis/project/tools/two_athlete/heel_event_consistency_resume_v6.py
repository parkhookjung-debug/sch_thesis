"""Verify step45 ->60 replay separately; extra optimizer steps disclosed."""
import argparse
from pathlib import Path
import numpy as np
import torch
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_hook_event_model_smoke_v1 import fingerprint
from heel_event_consistency_data_v6 import load
from heel_event_consistency_model_v6 import CoarseUniformHead,objective,scores


def verify(phase,output):
    if (output/'receipt.json').exists():
        if not read(output/'receipt.json')['weights_and_scores_exact']:raise ValueError('Prior restart failed')
        print(dict(new_optimizer_steps_this_run=0,cached_restart_verified=True));return
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    plan,labels,windows,y,weights,original,mirror=load(phase)
    original,mirror,targets,weight_tensor=(torch.from_numpy(a) for a in (original,mirror,y,weights))
    job=phase/'training/all_sources/seed_721/flip_consistency'
    state=torch.load(job/'weak_step_045.pt',map_location='cpu',weights_only=True)
    if (state['arm'],state['fold'],state['seed'],state['step'],state['plan_sha256'])!=('flip_consistency','all_sources',721,45,sha(phase/'training/plan.json')):
        raise ValueError('Wrong resume checkpoint')
    model=CoarseUniformHead();model.load_state_dict(state['model'],strict=True)
    optimizer=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=.001);optimizer.load_state_dict(state['optimizer'])
    fold=next(r for r in plan['folds'] if r['name']=='all_sources')
    for step in range(45,60):
        model.train();optimizer.zero_grad(set_to_none=True)
        loss=objective(model,original,mirror,targets,weight_tensor,windows,labels,fold['train_groups'],'flip_consistency',step+1)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
    actual_left,actual_right=scores(model,original),scores(model,mirror)
    prior=read(job/'scores.json');summary=read(job/'summary.json')
    exact=fingerprint(model)==summary['fingerprint'] and np.array_equal(actual_left,np.asarray(prior['original'],np.float32)) and np.array_equal(actual_right,np.asarray(prior['mirror'],np.float32))
    if not exact:raise ValueError('Restart weights/scores differ')
    output.mkdir(parents=True,exist_ok=True)
    write(output/'receipt.json',dict(weights_and_scores_exact=True,new_optimizer_steps_original_verification=15,
          from_step=45,to_step=60,checkpoint45_sha256=sha(job/'weak_step_045.pt'),final_fingerprint=fingerprint(model),
          source_training_summary_sha256=sha(job/'summary.json'),independent_accuracy=None,production_alerts=0))
    print(dict(new_optimizer_steps_this_run=15,weights_and_scores_exact=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();verify(args.phase,args.output)
