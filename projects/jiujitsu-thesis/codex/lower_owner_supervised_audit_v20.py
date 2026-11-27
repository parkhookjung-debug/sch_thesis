"""Replay all twelve heads uninterrupted and verify optimizer/history exactly."""
import argparse
from pathlib import Path
import torch
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_owner_supervised_prepare_v20 import verify
from lower_owner_supervised_train_v20 import samples
from lower_owner_supervised_v20 import ARMS,DIMS,SETTINGS,OwnerKindHead,fit_normalization,training_indices,loss


def same(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and set(a)==set(b) and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return isinstance(b,type(a)) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def audit(phase,output):
    plan=verify(phase);data=samples(phase);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    common=[r for r in data['gt'] if all(r['x'][a] is not None for a in ARMS)];rows=[]
    for fold in plan['folds']:
        indices,_=training_indices(common,fold);training=[common[i] for i in indices]
        for arm in ARMS:
            x=torch.stack([r['x'][arm] for r in training]);yo=torch.tensor([r['owner_target'] for r in training]);yk=torch.tensor([r['kind_target'] for r in training])
            norm=fit_normalization(x)
            for seed in SETTINGS['seeds']:
                folder=phase/'training'/fold['held_out_source']/arm/str(seed);cp=read(folder/'progress.json')
                path=folder/cp['checkpoint']
                if sha(path)!=cp['checkpoint_sha256']:raise ValueError('Checkpoint changed')
                state=torch.load(path,map_location='cpu',weights_only=True)
                if not same((state['mean'],state['scale']),norm):raise ValueError('Normalization mismatch')
                torch.manual_seed(seed);m=OwnerKindHead(DIMS[arm]);opt=torch.optim.AdamW(m.parameters(),lr=SETTINGS['lr'],weight_decay=SETTINGS['weight_decay']);history=[]
                for step in range(SETTINGS['steps']):
                    opt.zero_grad(set_to_none=True);v,details=loss(m,x,yo,yk,norm);v.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),SETTINGS['grad_clip']);opt.step()
                    history.append(dict(total=float(v.detach()),**details))
                if not same(m.state_dict(),state['model']) or not same(opt.state_dict(),state['optimizer']) or history!=state['history']:
                    raise ValueError('Interrupted vs uninterrupted learning differs')
                rows.append(dict(source=fold['held_out_source'],arm=arm,seed=seed,updates=100,model_exact=True,optimizer_exact=True,history_exact=True))
    verify(phase);output.mkdir(parents=True,exist_ok=True)
    write(output/'receipt.json',dict(models=rows,additional_audit_optimizer_updates=len(rows)*100,
        original_optimizer_updates=1200,normalization_training_only=True,independent_test=False,
        audit_not_additional_scored_model=True,frozen_source_unchanged=True))
    print(dict(replayed_models=len(rows),additional_audit_optimizer_updates=len(rows)*100,exact=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();audit(a.phase,a.output)
