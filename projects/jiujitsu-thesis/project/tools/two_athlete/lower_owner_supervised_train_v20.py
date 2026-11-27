"""Deterministic source-held-out small heads, fixed steps and fixed seed ensemble."""
import argparse
from pathlib import Path
import torch
from heel_setup_geometry_probe_v1 import read,sha,write
from recovery_probe import atomic_json
from bjj_head_train import save_state,fingerprint
from lower_owner_supervised_prepare_v20 import verify
from lower_owner_supervised_v20 import ARMS,DIMS,SETTINGS,OwnerKindHead,fit_normalization,training_indices,loss


def samples(phase):
    receipt=read(phase/'samples_receipt.json')
    if sha(phase/'samples.pt')!=receipt['samples_sha256']:raise ValueError('Samples changed')
    data=torch.load(phase/'samples.pt',map_location='cpu',weights_only=True)
    if data['plan_sha256']!=sha(phase/'plan.json'):raise ValueError('Samples/plan mismatch')
    return data


def train(phase,limit=100):
    plan=verify(phase);data=samples(phase);torch.set_num_threads(1);torch.use_deterministic_algorithms(True);new=0
    shared=[r for r in data['gt'] if all(r['x'][a] is not None for a in ARMS)]
    for fold in plan['folds']:
        indices,_=training_indices(shared,fold);train_rows=[shared[i] for i in indices]
        for arm in ARMS:
            x=torch.stack([r['x'][arm] for r in train_rows]);y_owner=torch.tensor([r['owner_target'] for r in train_rows],dtype=torch.long)
            y_kind=torch.tensor([r['kind_target'] for r in train_rows],dtype=torch.long)
            if set(y_kind.tolist())!={0,1}:raise ValueError('Two visible joint classes required in each training source')
            mean,scale=fit_normalization(x)
            for seed in SETTINGS['seeds']:
                folder=phase/'training'/fold['held_out_source']/arm/str(seed);folder.mkdir(parents=True,exist_ok=True)
                contract=dict(plan_sha256=sha(phase/'plan.json'),samples_sha256=sha(phase/'samples.pt'),fold=fold,arm=arm,seed=seed,
                    train_points=[dict(frame=r['frame'],reference_index=r['reference_index']) for r in train_rows],settings=SETTINGS)
                torch.manual_seed(seed);model=OwnerKindHead(DIMS[arm]);initial=fingerprint(model.state_dict())
                opt=torch.optim.AdamW(model.parameters(),lr=SETTINGS['lr'],weight_decay=SETTINGS['weight_decay']);history=[];step=0
                progress=folder/'progress.json'
                if progress.exists():
                    cp=read(progress)
                    if cp['contract']!=contract or sha(folder/cp['checkpoint'])!=cp['checkpoint_sha256']:raise ValueError('Training checkpoint changed')
                    state=torch.load(folder/cp['checkpoint'],map_location='cpu',weights_only=True)
                    if not torch.equal(state['mean'],mean) or not torch.equal(state['scale'],scale):raise ValueError('Train-only normalization changed')
                    model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);history=state['history'];step=state['step']
                else:
                    save_state(folder/'state_000.pt',dict(model=model.state_dict(),optimizer=opt.state_dict(),mean=mean,scale=scale,history=[],step=0,contract=contract))
                until=min(limit,SETTINGS['steps'])
                for index in range(step,until):
                    opt.zero_grad(set_to_none=True);value,details=loss(model,x,y_owner,y_kind,(mean,scale));value.backward()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),SETTINGS['grad_clip'])
                    if not torch.isfinite(value) or not torch.isfinite(norm):raise ValueError('Nonfinite supervised loss')
                    opt.step();new+=1;history.append(dict(total=float(value.detach()),**details))
                    if (index+1)%SETTINGS['checkpoint_every']==0 or index+1==until:
                        path=folder/f'state_{index+1:03d}.pt'
                        if path.exists():raise ValueError('Do not overwrite an existing training state')
                        save_state(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),mean=mean,scale=scale,history=history,step=index+1,contract=contract))
                        atomic_json(progress,dict(contract=contract,step=index+1,checkpoint=path.name,checkpoint_sha256=sha(path),
                            status='complete' if index+1==SETTINGS['steps'] else 'in_progress',initial_fingerprint=initial,
                            final_fingerprint=fingerprint(model.state_dict()),trainable_parameters=sum(p.numel() for p in model.parameters()),
                            held_out_labels_in_optimizer=False,train_points=len(train_rows),normalization_train_points=len(train_rows)))
                print(dict(fold=fold['held_out_source'],arm=arm,seed=seed,step=max(step,until),train_points=len(train_rows)),flush=True)
    verify(phase);print(dict(new_optimizer_updates_this_run=new),flush=True)


def predict(phase):
    plan=verify(phase);data=samples(phase);torch.set_num_threads(1);rows=[];receipts=[]
    for fold in plan['folds']:
        for arm in ARMS:
            models=[]
            for seed in SETTINGS['seeds']:
                folder=phase/'training'/fold['held_out_source']/arm/str(seed);cp=read(folder/'progress.json')
                if cp['status']!='complete' or cp['step']!=SETTINGS['steps']:raise ValueError('Incomplete head')
                path=folder/cp['checkpoint']
                if sha(path)!=cp['checkpoint_sha256']:raise ValueError('Head changed')
                state=torch.load(path,map_location='cpu',weights_only=True);model=OwnerKindHead(DIMS[arm]);model.load_state_dict(state['model']);model.eval()
                models.append((seed,model,state['mean'],state['scale']));receipts.append(dict(fold=fold['held_out_source'],arm=arm,seed=seed,checkpoint_sha256=sha(path),history=state['history'],train_points=cp['train_points']))
            for role in ('gt','candidates'):
                for r in data[role]:
                    if r['frame'] not in fold['test_frames']:continue
                    values=[]
                    if all(r['x'][a] is not None for a in ARMS):
                        for seed,model,mean,scale in models:
                            with torch.no_grad():owner,kind=model(r['x'][arm][None],mean,scale)
                            values.append(dict(seed=seed,owner_logit=float(owner[0]),kind_logits=kind[0].tolist()))
                    mean_owner=sum(v['owner_logit'] for v in values)/len(values) if values else None
                    mean_kind=torch.tensor([v['kind_logits'] for v in values]).mean(0).tolist() if values else None
                    rows.append(dict(frame=r['frame'],source_group=r['source_group'],arm=arm,fold=fold['held_out_source'],role=role,
                        index=r['reference_index'] if role=='gt' else r['candidate_index'],point=r['point'],
                        owner_target=r.get('owner_target'),kind_target=r.get('kind_target'),seed_logits=values,
                        owner_logit=mean_owner,kind_logits=mean_kind,supported=bool(values),trainable_backbone_parameters=0))
    folder=phase/'predictions';folder.mkdir(exist_ok=True)
    write(folder/'rows.json',rows);write(folder/'training_receipt.json',receipts)
    write(folder/'receipt.json',dict(files={n:sha(folder/n) for n in ('rows.json','training_receipt.json')},
        supervised_optimizer_updates=len(receipts)*SETTINGS['steps'],models=len(receipts),gt_points=10,candidate_points=32,
        ensemble_seeds=SETTINGS['seeds'],independent_test=False,checkpoint_selection='fixed step100 without evaluation feedback'))
    print(dict(models=len(receipts),supervised_optimizer_updates=len(receipts)*SETTINGS['steps'],out_of_fold_predictions=len(rows)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);p.add_argument('--limit',type=int,default=100);p.add_argument('--predict-only',action='store_true');a=p.parse_args()
    if a.predict_only:predict(a.phase)
    else:
        lock=a.phase/'.training.lock'
        with lock.open('x') as f:f.write('source-held-out supervised heads')
        try:train(a.phase,a.limit)
        finally:lock.unlink()
