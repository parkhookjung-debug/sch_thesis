"""Three fixed arms x three seeds x three folds, same head and optimizer steps."""
import argparse
from pathlib import Path
import numpy as np
import torch
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_hook_event_model_smoke_v1 import fingerprint
from youtube_event_train_v1 import save_checkpoint
from recovery_probe import atomic_json
from youtube_event_diversity_v2 import weak_diagnostic
from heel_event_consistency_v6 import SETTINGS,ARMS,training_indices
from heel_event_consistency_data_v6 import load
from heel_event_consistency_model_v6 import CoarseUniformHead,objective,scores


def run(phase):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    plan,labels,windows,y,weights,original,mirror=load(phase)
    original,mirror,targets,weight_tensor=(torch.from_numpy(a) for a in (original,mirror,y,weights))
    folder=phase/'training';folder.mkdir(exist_ok=True)
    write(folder/'plan.json',dict(input_receipt_sha256=sha(phase/'inputs/receipt.json'),
          feature_receipt_sha256=sha(phase/'features/receipt.json'),settings=SETTINGS,arms=list(ARMS),
          torch=torch.__version__,training_unknown=0,training_competition=0,code_sha256=sha(Path(__file__))))
    plan_sha=sha(folder/'plan.json');results=[];updates=0
    for fold in plan['folds']:
        selected=training_indices(windows,fold['train_groups'])
        if any(windows[i]['source_group']==fold['held_group'] for i in selected):raise ValueError('Held group leakage')
        for seed in SETTINGS['seeds']:
            init_hash=None
            for arm in ARMS:
                job=folder/fold['name']/f'seed_{seed}'/arm;job.mkdir(parents=True,exist_ok=True)
                torch.manual_seed(seed);model=CoarseUniformHead()
                initial_hash=fingerprint(model)
                if init_hash is not None and initial_hash!=init_hash:raise ValueError('Unequal initialization across arms')
                init_hash=initial_hash
                optimizer=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=.001)
                path=job/'progress.json'
                progress=read(path) if path.exists() else dict(step=0,plan_sha256=plan_sha,checkpoint=None,checkpoint_sha256=None,losses=[])
                if progress['plan_sha256']!=plan_sha:raise ValueError('Training plan changed')
                if progress['step']:
                    checkpoint=folder/progress['checkpoint']
                    if sha(checkpoint)!=progress['checkpoint_sha256']:raise ValueError('Checkpoint changed')
                    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
                    if (state['arm'],state['fold'],state['seed'],state['step'],state['plan_sha256'])!=(arm,fold['name'],seed,progress['step'],plan_sha):raise ValueError('Checkpoint identity')
                    model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer'])
                for step in range(progress['step'],60):
                    model.train();optimizer.zero_grad(set_to_none=True)
                    loss=objective(model,original,mirror,targets,weight_tensor,windows,labels,fold['train_groups'],arm,step+1)
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                    updates+=1;progress['step']=step+1;progress['losses'].append(float(loss.detach()))
                    if progress['step']%15==0:
                        checkpoint=job/f"weak_step_{progress['step']:03d}.pt"
                        save_checkpoint(checkpoint,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                            step=progress['step'],arm=arm,fold=fold['name'],seed=seed,plan_sha256=plan_sha,
                            purpose='AI_weak_development_pilot_not_validated_detector',route='flip_consistency_v6'))
                        progress['checkpoint']=str(checkpoint.relative_to(folder));progress['checkpoint_sha256']=sha(checkpoint)
                        atomic_json(path,progress)
                left,right=scores(model,original),scores(model,mirror)
                held=np.array([w['source_group']==fold['held_group'] for w in windows])
                pair=(left+right)*.5
                write(job/'scores.json',dict(keys=[w['key'] for w in windows],original=left.tolist(),mirror=right.tolist(),mirror_pair=pair.tolist(),independent_accuracy=None))
                result=dict(fold=fold['name'],seed=seed,arm=arm,train_groups=fold['train_groups'],held_group=fold['held_group'],
                            training_observed_windows=len(selected),training_keys=[windows[i]['key'] for i in selected],
                            parameters=sum(p.numel() for p in model.parameters()),initial_fingerprint=initial_hash,
                            fingerprint=fingerprint(model),checkpoint=progress['checkpoint'],checkpoint_sha256=progress['checkpoint_sha256'],
                            original_optimizer_steps=60,held_original=weak_diagnostic(left[held],y[held,1],weights[held,1]),
                            held_pair=weak_diagnostic(pair[held],y[held,1],weights[held,1]),
                            held_mean_absolute_flip_gap=float(np.mean(np.abs(left[held]-right[held]))) if held.any() else None,
                            held_point5_crossings=int(np.sum((left[held]>=.5)!=(right[held]>=.5))) if held.any() else None,
                            training_final_loss=progress['losses'][-1],independent_accuracy=None,tap_trained=False,notifications=[])
                if result['parameters']!=22884:raise ValueError('Unequal model capacity')
                write(job/'summary.json',result);results.append(result)
                print(f"{fold['name']}/seed{seed}/{arm}: step60 complete",flush=True)
    for path,digest in plan['protected'].items():
        if sha(Path(path))!=digest:raise ValueError('Prior review/model changed')
    write(folder/'summary.json',dict(models=results,original_models=27,original_optimizer_steps=1620,
          frozen_encoder=True,new_ground_truth=0,independent_accuracy=None,production_model_promoted=False,production_alerts=0))
    write(folder/'receipt.json',dict(files={str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*'))
          if p.is_file() and p.name in ('scores.json','summary.json')},plan_sha256=plan_sha,
          fingerprints={r['fold']+'/'+str(r['seed'])+'/'+r['arm']:r['fingerprint'] for r in results},new_ground_truth=0))
    print(dict(new_optimizer_steps_this_run=updates,original_models=27,independent_accuracy=None,alerts=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',type=Path,required=True);args=parser.parse_args()
    folder=args.phase/'training';folder.mkdir(parents=True,exist_ok=True);lock=folder/'.running.lock'
    with lock.open('x') as file:file.write('fixed three-arm weak learning')
    try:run(args.phase)
    finally:lock.unlink()
